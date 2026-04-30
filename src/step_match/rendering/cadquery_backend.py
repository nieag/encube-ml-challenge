from __future__ import annotations

from pathlib import Path

import numpy as np

from step_match.rendering.base import Renderer


class CadQueryRenderer(Renderer):
    """Render STEP files into simple grayscale line drawings using CadQuery."""

    _LEGACY_VIEW_ROTATIONS = {
        "front": (0.0, 0.0, 0.0),
        "back": (0.0, 180.0, 0.0),
        "top": (-90.0, 0.0, 0.0),
        "bottom": (90.0, 0.0, 0.0),
        "left": (0.0, 90.0, 0.0),
        "right": (0.0, -90.0, 0.0),
        "iso": (-35.264, 45.0, 0.0),
    }

    _VIEW_PRESETS = {
        "legacy": _LEGACY_VIEW_ROTATIONS,
        # Derived from the best physically plausible remap found by the view benchmark.
        "aligned_v1": {
            "front": _LEGACY_VIEW_ROTATIONS["bottom"],
            "back": _LEGACY_VIEW_ROTATIONS["top"],
            "top": _LEGACY_VIEW_ROTATIONS["back"],
            "bottom": _LEGACY_VIEW_ROTATIONS["front"],
            "left": _LEGACY_VIEW_ROTATIONS["right"],
            "right": _LEGACY_VIEW_ROTATIONS["left"],
            "iso": _LEGACY_VIEW_ROTATIONS["iso"],
        },
    }

    def __init__(
        self,
        image_size: int = 768,
        margin: int = 20,
        line_thickness: int = 2,
        view_preset: str = "aligned_v1",
    ) -> None:
        self.image_size = image_size
        self.margin = margin
        self.line_thickness = line_thickness
        if view_preset not in self._VIEW_PRESETS:
            raise ValueError(f"Unknown view preset: {view_preset}")
        self.view_preset = view_preset
        try:
            import cadquery as cq  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "CadQuery is not installed. Install the optional 'cad' dependencies to enable rendering."
            ) from exc
        self.cq = cq

    def render(
        self,
        step_path: Path,
        view_name: str,
        extra_rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        preset = self._VIEW_PRESETS[self.view_preset]
        if view_name not in preset:
            raise ValueError(f"Unsupported view: {view_name}")
        shape = self.cq.importers.importStep(str(step_path))
        vals = shape.vals()
        if not vals:
            return np.full((self.image_size, self.image_size), 255, dtype=np.uint8)
        compound = vals[0] if len(vals) == 1 else self.cq.Compound.makeCompound(vals)
        rx, ry, rz = preset[view_name]
        rx += extra_rotation[0]
        ry += extra_rotation[1]
        rz += extra_rotation[2]
        rotated = compound.rotate((0, 0, 0), (1, 0, 0), rx)
        rotated = rotated.rotate((0, 0, 0), (0, 1, 0), ry)
        rotated = rotated.rotate((0, 0, 0), (0, 0, 1), rz)
        edges = rotated.Edges()
        if not edges:
            return np.full((self.image_size, self.image_size), 255, dtype=np.uint8)

        points = []
        segments = []
        for edge in edges:
            samples = self._sample_edge(edge)
            if len(samples) < 2:
                continue
            segments.append(samples)
            points.extend(samples)

        if not points:
            return np.full((self.image_size, self.image_size), 255, dtype=np.uint8)

        xs = np.array([p[0] for p in points], dtype=np.float32)
        ys = np.array([p[1] for p in points], dtype=np.float32)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        width = max(x_max - x_min, 1e-6)
        height = max(y_max - y_min, 1e-6)
        scale = min(
            (self.image_size - 2 * self.margin) / width,
            (self.image_size - 2 * self.margin) / height,
        )
        canvas = np.full((self.image_size, self.image_size), 255, dtype=np.uint8)
        for segment in segments:
            pts = []
            for x, y in segment:
                px = int((x - x_min) * scale + self.margin)
                py = int((y_max - y) * scale + self.margin)
                pts.append([px, py])
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32)
                import cv2

                cv2.polylines(
                    canvas,
                    [arr],
                    isClosed=False,
                    color=0,
                    thickness=self.line_thickness,
                    lineType=cv2.LINE_AA,
                )
        return canvas

    def _sample_edge(self, edge: object) -> list[tuple[float, float]]:
        adaptor = self.cq.occ_impl.shapes.Edge(edge.wrapped)

        # `positionAt()` occasionally raises `Standard_Failure` on imported STEP
        # edges. Prefer CadQuery's own discretization when available, then fall
        # back to a simple endpoint segment instead of aborting the whole render.
        discretize = getattr(adaptor, "discretize", None)
        if callable(discretize):
            try:
                points = discretize(64)
                sampled = [self._project_xy(point) for point in points]
                if len(sampled) >= 2:
                    return sampled
            except Exception:
                pass

        try:
            sampled = []
            for t in np.linspace(0.0, 1.0, 64):
                point = adaptor.positionAt(float(t))
                sampled.append(self._project_xy(point))
            if len(sampled) >= 2:
                return sampled
        except Exception:
            pass

        start_point = self._get_point(adaptor, "startPoint")
        end_point = self._get_point(adaptor, "endPoint")
        if start_point is not None and end_point is not None:
            return [start_point, end_point]
        return []

    def _get_point(self, edge: object, method_name: str) -> tuple[float, float] | None:
        method = getattr(edge, method_name, None)
        if not callable(method):
            return None
        try:
            return self._project_xy(method())
        except Exception:
            return None

    @staticmethod
    def _project_xy(point: object) -> tuple[float, float]:
        return (float(point.x), float(point.y))
