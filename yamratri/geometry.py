"""ฟังก์ชันเรขาคณิตพื้นฐาน (pure Python — ไม่ต้องพึ่ง shapely)."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

Point = Tuple[float, float]


def point_in_polygon(pt: Point, poly: Sequence[Point]) -> bool:
    """ray casting: จุดอยู่ใน polygon หรือไม่."""
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _dist_point_segment(p: Point, a: Point, b: Point) -> float:
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    if seg2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def distance_to_polygon_edge(pt: Point, poly: Sequence[Point]) -> float:
    """ระยะสั้นสุดจากจุดถึงขอบ polygon (ไม่สนว่าอยู่ในหรือนอก)."""
    n = len(poly)
    return min(_dist_point_segment(pt, poly[i], poly[(i + 1) % n]) for i in range(n))


def signed_distance(pt: Point, poly: Sequence[Point]) -> float:
    """ระยะมีเครื่องหมาย: ลบ = อยู่ใน polygon, บวก = อยู่นอก."""
    d = distance_to_polygon_edge(pt, poly)
    return -d if point_in_polygon(pt, poly) else d


def torso_angle_from_vertical(shoulder_mid: Point, hip_mid: Point) -> Optional[float]:
    """มุม (องศา) ของเส้นไหล่→สะโพก เทียบแนวดิ่ง: 0 = ยืนตรง, 90 = นอนราบ (ใช้พิกัด pixel)."""
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
