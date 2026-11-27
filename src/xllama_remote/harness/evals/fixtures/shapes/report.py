"""A one-line report of the floor area of a flat."""

from geometry import area_rect, area_square


def floor_area(rooms):
    """rooms: (width, height) pairs; a single number is a square room."""
    total = 0
    for room in rooms:
        total += area_square(room) if isinstance(room, (int, float)) else area_rect(*room)
    return total


if __name__ == "__main__":
    print(f"Total: {floor_area([(4, 5), (3, 3), 2])} m²")
