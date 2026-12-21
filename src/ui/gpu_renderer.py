"""
Аппаратный GPU-рендерер на OpenGL 3.3 Core (ModernGL + Pygame OpenGL).
Все визуальные эффекты (Огненный шар, Теневые клоны с дымом, Чидори), конвертация BGR->RGB
и наложение HUD выполняются в одном проходе GLSL-шейдера на видеокарте (120–240+ FPS).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import time

import moderngl
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from src.utils.logger import get_logger
from src.vision.segmentation import PersonSegmenter

logger = get_logger(__name__)

VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;

void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    // Верхний левый угол экрана -> (0, 0), нижний правый -> (1, 1)
    v_uv = vec2(0.5 * in_pos.x + 0.5, 0.5 - 0.5 * in_pos.y);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_frame;
uniform sampler2D u_mask;
uniform sampler2D u_hud;

uniform vec2  u_res;
uniform float u_time;

// Теневые клоны (Kage Bunshin)
uniform float u_clone_active;
uniform float u_clone_vis;
uniform float u_clone_smoke;

// Огненный шар (Katon: Goukakyuu)
uniform float u_fire_intensity;
uniform vec2  u_fire_pos;
uniform float u_fire_radius;

// Чёрное пламя (Аматэрасу)
uniform float u_amaterasu_intensity;
uniform float u_amaterasu_radius;

// Чидори (Тысяча птиц)
uniform float u_chidori_intensity;
uniform vec2  u_chidori_pos;

// Шаринган (Клан Учиха)
uniform float u_sharingan_intensity;
uniform vec3  u_eye_left;
uniform vec3  u_eye_right;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; i++) {
        v += amp * vnoise(p);
        p = rot * p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

vec3 sampleCamRGB(vec2 uv) {
    vec2 cuv = clamp(uv, vec2(0.001), vec2(0.999));
    return texture(u_frame, cuv).bgr;
}

float samplePersonMask(vec2 uv) {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    float m = texture(u_mask, uv).r;
    return smoothstep(0.22, 0.78, m);
}

vec3 renderShadowClones(vec2 uv, vec3 base_rgb) {
    vec3 col = base_rgb;
    vec2 pivot = vec2(0.5, 0.94);

    // 4 клона на заднем плане: дальние слева/справа, затем ближние слева/справа
    float shifts[4] = float[4](-0.33, 0.33, -0.185, 0.185);
    float scales[4] = float[4](0.80, 0.80, 0.90, 0.90);
    float opac[4]   = float[4](0.84, 0.84, 0.93, 0.93);

    for (int i = 0; i < 4; i++) {
        float bob = 0.006 * sin(u_time * 3.6 + float(i) * 1.7);
        vec2 cuv = (uv - pivot - vec2(shifts[i], bob)) / scales[i] + pivot;
        float cmask = samplePersonMask(cuv) * opac[i] * u_clone_vis;
        if (cmask > 0.005) {
            vec3 cimg = sampleCamRGB(cuv);
            col = mix(col, cimg, cmask);
        }
    }

    // Настоящий пользователь поверх всех клонов на переднем плане
    float fg = samplePersonMask(uv);
    col = mix(col, base_rgb, fg);

    // Клубы аниме-дыма «ПУФ!» при появлении и исчезновении клонов
    if (u_clone_smoke > 0.01) {
        float aspect = u_res.x / max(u_res.y, 1.0);
        float smoke_acc = 0.0;
        for (int i = 0; i < 4; i++) {
            vec2 center = vec2(0.5 + shifts[i], 0.58);
            vec2 dp = (uv - center) * vec2(aspect, 1.0);
            float dist = length(dp);
            float n = fbm(dp * 6.5 - vec2(0.0, u_time * 1.8) + float(i) * 4.3);
            float cloud = smoothstep(0.32 * u_clone_smoke + 0.06, 0.02, dist - n * 0.16);
            smoke_acc = max(smoke_acc, cloud);
        }
        vec3 smoke_col = vec3(0.95, 0.96, 0.98);
        col = mix(col, smoke_col, clamp(smoke_acc * u_clone_smoke * 0.88, 0.0, 0.92));
    }
    return col;
}

vec3 computeFireball(vec2 uv, inout vec2 distort_uv) {
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 p = (uv - u_fire_pos) * vec2(aspect, 1.0);

    // Вытягивание языков пламени вверх (в экранных координатах верх — это отрицательный p.y)
    vec2 flame_p = p;
    if (flame_p.y < 0.0) {
        flame_p.x *= 1.0 + (-flame_p.y) * 0.85;
        flame_p.y *= 0.68;
    }

    float dist = length(flame_p);
    float flow_t = u_time * 4.2;
    float turb1 = fbm(flame_p * 7.5 + vec2(0.0, flow_t));
    float turb2 = fbm(flame_p * 15.0 + vec2(turb1 * 2.2, flow_t * 1.55));
    float turb = turb1 * 0.65 + turb2 * 0.35;

    // Тепловое преломление воздуха вокруг огненного шара
    float heat_zone = smoothstep(u_fire_radius * 2.3, 0.0, dist) * u_fire_intensity;
    distort_uv += vec2(turb1 - 0.5, turb2 - 0.5) * 0.018 * heat_zone;

    float core_field = (u_fire_radius * (0.78 + 0.55 * turb)) - dist;
    float heat = clamp(core_field / max(0.04, u_fire_radius * 0.72), 0.0, 1.0) * u_fire_intensity;

    // Мягкое внешнее зарево
    float halo = exp(-dist / max(0.03, u_fire_radius * 0.85)) * 0.55 * u_fire_intensity;
    float temp = clamp(heat * 1.25 + halo * 0.45, 0.0, 1.35);

    // Температурная палитра абсолютно чёрного тела (алый -> оранжевый -> жёлтый -> белый)
    vec3 fire_rgb = vec3(
        smoothstep(0.02, 0.42, temp) * 1.25,
        smoothstep(0.22, 0.82, temp) * 1.05,
        smoothstep(0.62, 1.20, temp) * 0.95
    );

    // Летящие вверх раскалённые искры
    vec2 spark_uv = p * 26.0 + vec2(sin(u_time * 2.0) * 1.5, u_time * 11.0);
    vec2 cell = floor(spark_uv);
    vec2 local = fract(spark_uv) - 0.5;
    float rnd = hash21(cell);
    if (rnd > 0.90 && dist < u_fire_radius * 2.4) {
        vec2 offset = vec2(fract(rnd * 13.7) - 0.5, fract(rnd * 29.3) - 0.5) * 0.5;
        float sd = length(local - offset);
        float spark = smoothstep(0.14, 0.01, sd) * u_fire_intensity;
        fire_rgb += vec3(1.0, 0.78, 0.32) * spark * 1.5;
    }

    return fire_rgb;
}

vec4 computeAmaterasu(vec2 uv) {
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 p = (uv - u_fire_pos) * vec2(aspect, 1.0);
    vec2 flame_p = p;
    if (flame_p.y < 0.0) {
        flame_p.x *= 1.0 + (-flame_p.y) * 0.85;
        flame_p.y *= 0.68;
    }

    float dist = length(flame_p);
    float flow_t = u_time * 3.2;
    float turb1 = fbm(flame_p * 8.0 + vec2(0.0, flow_t));
    float turb2 = fbm(flame_p * 15.0 + vec2(turb1 * 1.8, flow_t * 1.4));
    float turb = turb1 * 0.65 + turb2 * 0.35;

    float field = u_amaterasu_radius * (0.78 + 0.55 * turb) - dist;
    float body = smoothstep(-u_amaterasu_radius * 0.12, u_amaterasu_radius * 0.16, field);
    float rim = 1.0 - smoothstep(0.0, u_amaterasu_radius * 0.18, abs(field));
    float halo = exp(-dist / max(0.03, u_amaterasu_radius * 1.1));
    float alpha = clamp((body * 0.96 + halo * 0.08) * u_amaterasu_intensity, 0.0, 0.96);

    vec3 black_flame = vec3(0.006, 0.003, 0.012);
    vec3 crimson_edge = vec3(0.20, 0.012, 0.035);
    vec3 flame_rgb = mix(black_flame, crimson_edge, clamp(rim * 0.5, 0.0, 0.5));
    return vec4(flame_rgb, alpha);
}

vec3 computeChidori(vec2 uv) {
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 p = (uv - u_chidori_pos) * vec2(aspect, 1.0);
    float r = length(p);
    float theta = atan(p.y, p.x);

    // Дискретизация времени для резкого «перескакивания» дуг молний
    float snap_t = floor(u_time * 26.0) * 0.37;

    // Слепящее плазменное ядро в ладони
    float pulse = 1.0 + 0.22 * sin(u_time * 42.0);
    float core = (0.018 * pulse) / (r * r + 0.0009);
    float aura = exp(-r * 6.5) * 0.65;

    float bolts = 0.0;
    // 10 главных ветвящихся разрядов молний вокруг руки
    for (int i = 0; i < 10; i++) {
        float fi = float(i);
        float base_ang = -3.14159 + fi * 0.628318 + 0.35 * sin(snap_t * 3.1 + fi * 2.3);
        float d_ang = atan(sin(theta - base_ang), cos(theta - base_ang));

        float jag = (fbm(vec2(r * 24.0 - snap_t * 7.0, fi * 5.7 + snap_t * 4.3)) - 0.5) * 0.85;
        float reach = (0.16 + 0.14 * hash21(vec2(fi, snap_t))) * u_chidori_intensity;
        float radial_mask = smoothstep(reach, reach * 0.15, r) * smoothstep(0.005, 0.03, r);

        float arc_dist = abs(d_ang + jag * (0.35 + r * 2.2)) * r;
        float bolt = (0.0014 / (arc_dist + 0.0009)) * radial_mask;
        bolts += bolt;
    }

    // Кольцевая электрическая паутина вокруг ядра
    float web_n = abs(fbm(p * 22.0 + vec2(snap_t * 3.0, -snap_t * 2.5)) - 0.48);
    float web = (0.004 / (web_n + 0.006)) * exp(-r * 9.0) * 0.35;

    float energy = (core * 0.14 + aura + bolts * 0.28 + web) * u_chidori_intensity;
    vec3 cyan_elec = vec3(0.28, 0.72, 1.0) * energy + vec3(0.85, 0.96, 1.0) * pow(max(energy * 0.55, 0.0), 2.0);
    return clamp(cyan_elec, 0.0, 2.5);
}

vec3 computeSharinganEye(vec2 uv, vec3 base_rgb, vec3 eye_data, float intensity) {
    if (eye_data.z <= 0.001) {
        return base_rgb;
    }
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 p = (uv - eye_data.xy) * vec2(aspect, 1.0);
    float r = length(p);
    float r_norm = r / eye_data.z;

    if (r_norm > 2.2) {
        return base_rgb;
    }

    float iris_mask = smoothstep(1.06, 0.78, r_norm) * 0.88 * intensity;
    vec3 iris_col = mix(vec3(0.95, 0.04, 0.07), vec3(0.55, 0.01, 0.03), smoothstep(0.25, 1.0, r_norm));

    float limbal = smoothstep(0.14, 0.03, abs(r_norm - 0.92));
    float orbit_ring = smoothstep(0.055, 0.015, abs(r_norm - 0.56));
    float pupil = smoothstep(0.26, 0.19, r_norm);

    float angle = atan(p.y, p.x) - u_time * 2.4;
    vec2 p_rot = vec2(cos(angle), sin(angle)) * r_norm;
    float tomoe_mask = 0.0;
    for (int i = 0; i < 3; i++) {
        float a0 = float(i) * 2.0943951;
        vec2 t_pos = vec2(cos(a0), sin(a0)) * 0.56;
        float d_head = length(p_rot - t_pos);
        tomoe_mask = max(tomoe_mask, smoothstep(0.13, 0.07, d_head));

        float a_tail = a0 - 0.34;
        vec2 tail_pos = vec2(cos(a_tail), sin(a_tail)) * 0.54;
        float d_tail = length(p_rot - tail_pos);
        tomoe_mask = max(tomoe_mask, smoothstep(0.085, 0.035, d_tail));
    }

    float dark = clamp(max(max(pupil, limbal * 0.85), max(orbit_ring * 0.75, tomoe_mask)), 0.0, 1.0);
    vec3 sharingan_rgb = mix(iris_col, vec3(0.03, 0.01, 0.02), dark);

    float glow = exp(-r_norm * 1.45) * 0.24 * intensity;
    return mix(base_rgb, sharingan_rgb, iris_mask) + vec3(0.88, 0.05, 0.08) * glow;
}

void main() {
    vec2 cam_uv = v_uv;
    vec3 fire_add = vec3(0.0);

    if (u_fire_intensity > 0.005) {
        fire_add = computeFireball(v_uv, cam_uv);
    }

    vec3 color = sampleCamRGB(cam_uv);

    if (u_clone_active > 0.5 && (u_clone_vis > 0.005 || u_clone_smoke > 0.005)) {
        color = renderShadowClones(cam_uv, color);
    }

    // Аддитивное свечение Огненного шара и Чидори
    color += fire_add;

    if (u_amaterasu_intensity > 0.005) {
        vec4 amaterasu = computeAmaterasu(v_uv);
        color = mix(color, amaterasu.rgb, amaterasu.a);
    }

    if (u_chidori_intensity > 0.005) {
        color += computeChidori(v_uv);
    }

    if (u_sharingan_intensity > 0.005) {
        color = computeSharinganEye(v_uv, color, u_eye_left, u_sharingan_intensity);
        color = computeSharinganEye(v_uv, color, u_eye_right, u_sharingan_intensity);
        float vig = smoothstep(0.35, 1.15, length((v_uv - 0.5) * vec2(1.4, 1.0)));
        color = mix(color, color * vec3(1.0, 0.65, 0.65) + vec3(0.14, 0.0, 0.02), vig * 0.35 * u_sharingan_intensity);
    }

    // Мягкий тонмаппинг ярких бликов, чтобы плазма и ядро огня не выгорали плоско
    color = color / (1.0 + max(vec3(0.0), color - 1.0) * 0.45);
    color = clamp(color, 0.0, 1.0);

    // Наложение прозрачного слоя HUD (BGRA -> RGB + Alpha)
    vec4 hud_raw = texture(u_hud, v_uv);
    vec3 hud_rgb = hud_raw.bgr;
    color = mix(color, hud_rgb, hud_raw.a);

    fragColor = vec4(color, 1.0);
}
"""


@dataclass
class GPUShaderUniforms:
    """Параметры активных эффектов для передачи в GLSL-шейдер на каждом кадре."""

    clone_active: float = 0.0
    clone_vis: float = 0.0
    clone_smoke: float = 0.0

    fire_intensity: float = 0.0
    fire_pos: tuple[float, float] = (0.5, 0.55)
    fire_radius: float = 0.14

    amaterasu_intensity: float = 0.0
    amaterasu_radius: float = 0.14

    chidori_intensity: float = 0.0
    chidori_pos: tuple[float, float] = (0.6, 0.58)

    sharingan_intensity: float = 0.0
    eye_left: tuple[float, float, float] = (0.0, 0.0, 0.0)
    eye_right: tuple[float, float, float] = (0.0, 0.0, 0.0)


class GPURenderer:
    """Управляет OpenGL 3.3 окном, GPU-текстурами, GLSL-шейдером и вводом с клавиатуры."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        window_name: str = "Naruto Hand Seals CV [GPU]",
        vsync: bool = False,
        target_fps: int = 120,
    ) -> None:
        self.tex_width = width
        self.tex_height = height
        self.win_width = width
        self.win_height = height
        self.window_name = window_name
        self.vsync = vsync
        self.target_fps = max(0, int(target_fps))
        self._fullscreen = False

        pygame.display.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
        )

        self._flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        pygame.display.set_mode(
            (self.win_width, self.win_height),
            self._flags,
            vsync=1 if self.vsync else 0,
        )
        pygame.display.set_caption(self.window_name)

        self.ctx = moderngl.create_context()
        self.gpu_name = str(self.ctx.info.get("GL_RENDERER", "OpenGL 3.3 GPU"))
        logger.info("GPU-рендерер инициализирован: %s", self.gpu_name)

        self.prog = self.ctx.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER,
        )

        quad = np.array(
            [
                -1.0, -1.0,
                 1.0, -1.0,
                -1.0,  1.0,
                 1.0,  1.0,
            ],
            dtype=np.float32,
        )
        self.vbo = self.ctx.buffer(quad.tobytes())
        self.vao = self.ctx.simple_vertex_array(self.prog, self.vbo, "in_pos")

        self.tex_frame: moderngl.Texture | None = None
        self.tex_hud: moderngl.Texture | None = None
        self._ensure_frame_textures(width, height)

        self.tex_mask = self.ctx.texture(
            (PersonSegmenter.MASK_WIDTH, PersonSegmenter.MASK_HEIGHT),
            1,
            alignment=1,
        )
        self.tex_mask.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.prog["u_frame"].value = 0
        self.prog["u_mask"].value = 1
        self.prog["u_hud"].value = 2

        self._last_uploaded_frame_id: int = -1
        self._start_ts = time.perf_counter()
        self._clock = pygame.time.Clock()

    def _ensure_frame_textures(self, width: int, height: int) -> None:
        if (
            self.tex_frame is not None
            and self.tex_hud is not None
            and width == self.tex_width
            and height == self.tex_height
        ):
            return

        if self.tex_frame is not None:
            self.tex_frame.release()
        if self.tex_hud is not None:
            self.tex_hud.release()

        self.tex_width = width
        self.tex_height = height

        self.tex_frame = self.ctx.texture((width, height), 3, alignment=1)
        self.tex_frame.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.tex_hud = self.ctx.texture((width, height), 4, alignment=1)
        self.tex_hud.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def toggle_fullscreen(self) -> None:
        """Переключает оконный и полноэкранный режимы (клавиша F)."""
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            pygame.display.set_mode((0, 0), pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN)
        else:
            pygame.display.set_mode(
                (self.tex_width, self.tex_height),
                self._flags,
                vsync=1 if self.vsync else 0,
            )
        self.win_width, self.win_height = pygame.display.get_window_size()
        self.ctx.viewport = (0, 0, self.win_width, self.win_height)

    def poll_keys(self) -> tuple[bool, list[int]]:
        """
        Обрабатывает события окна Pygame/SDL2.
        Возвращает (running, список ASCII-кодов нажатых клавиш).
        """
        keys: list[int] = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, keys
            if event.type == pygame.VIDEORESIZE and not self._fullscreen:
                self.win_width, self.win_height = max(320, event.w), max(240, event.h)
                self.ctx.viewport = (0, 0, self.win_width, self.win_height)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    keys.append(27)
                elif event.key == pygame.K_f:
                    self.toggle_fullscreen()
                elif 32 <= event.key <= 126:
                    # Независимо от раскладки клавиатуры (ENG / РУС)
                    keys.append(event.key)
                elif event.unicode and len(event.unicode) == 1:
                    code = ord(event.unicode)
                    if 32 <= code <= 126:
                        keys.append(code)
        return True, keys

    def render_frame(
        self,
        frame_id: int,
        frame_bgr: np.ndarray,
        mask_u8: np.ndarray | None,
        hud_bgra: np.ndarray,
        hud_updated: bool,
        uniforms: GPUShaderUniforms,
    ) -> None:
        """Загружает изменившиеся текстуры в VRAM и отрисовывает кадр на GPU."""
        fh, fw = frame_bgr.shape[:2]
        self._ensure_frame_textures(fw, fh)
        assert self.tex_frame is not None and self.tex_hud is not None

        # Кадр камеры загружаем в VRAM только тогда, когда от камеры реально пришёл новый frame_id!
        if frame_id != self._last_uploaded_frame_id:
            self.tex_frame.write(np.ascontiguousarray(frame_bgr).data)
            self._last_uploaded_frame_id = frame_id

        if mask_u8 is not None and uniforms.clone_active > 0.5:
            self.tex_mask.write(mask_u8.data)

        if hud_updated:
            self.tex_hud.write(hud_bgra.data)

        self.prog["u_res"].value = (float(self.win_width), float(self.win_height))
        self.prog["u_time"].value = float(time.perf_counter() - self._start_ts)

        self.prog["u_clone_active"].value = float(uniforms.clone_active)
        self.prog["u_clone_vis"].value = float(uniforms.clone_vis)
        self.prog["u_clone_smoke"].value = float(uniforms.clone_smoke)

        self.prog["u_fire_intensity"].value = float(uniforms.fire_intensity)
        self.prog["u_fire_pos"].value = (float(uniforms.fire_pos[0]), float(uniforms.fire_pos[1]))
        self.prog["u_fire_radius"].value = float(uniforms.fire_radius)
        self.prog["u_amaterasu_intensity"].value = float(uniforms.amaterasu_intensity)
        self.prog["u_amaterasu_radius"].value = float(uniforms.amaterasu_radius)

        self.prog["u_chidori_intensity"].value = float(uniforms.chidori_intensity)
        self.prog["u_chidori_pos"].value = (
            float(uniforms.chidori_pos[0]),
            float(uniforms.chidori_pos[1]),
        )

        self.prog["u_sharingan_intensity"].value = float(uniforms.sharingan_intensity)
        self.prog["u_eye_left"].value = (
            float(uniforms.eye_left[0]),
            float(uniforms.eye_left[1]),
            float(uniforms.eye_left[2]),
        )
        self.prog["u_eye_right"].value = (
            float(uniforms.eye_right[0]),
            float(uniforms.eye_right[1]),
            float(uniforms.eye_right[2]),
        )

        self.ctx.viewport = (0, 0, self.win_width, self.win_height)
        self.tex_frame.use(location=0)
        self.tex_mask.use(location=1)
        self.tex_hud.use(location=2)

        self.vao.render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()

        if self.target_fps > 0 and not self.vsync:
            self._clock.tick(self.target_fps)

    def close(self) -> None:
        """Освобождает текстуры, буферы OpenGL и закрывает окно."""
        for obj in (self.tex_frame, self.tex_mask, self.tex_hud, self.vao, self.vbo, self.prog):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        if pygame.display.get_init():
            pygame.display.quit()
