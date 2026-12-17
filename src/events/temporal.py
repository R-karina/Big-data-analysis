from collections import deque


class TemporalConfirmer:
    # Подтверждение по последовательным кадрам

    def __init__(self, min_frames: int = 5):
        self.min_frames = min_frames
        self.frame_counts = {}

    def update(self, qualified_track_ids: list[int]) -> set[int]:
        current_ids = set(qualified_track_ids)

        for track_id in list(self.frame_counts):
            if track_id not in current_ids:
                del self.frame_counts[track_id]

        for track_id in current_ids:
            self.frame_counts[track_id] = (
                self.frame_counts.get(track_id, 0) + 1
            )

        return {
            track_id
            for track_id, count in self.frame_counts.items()
            if count >= self.min_frames
        }


class TemporalConfirm:
    # Подтверждение N из M кадров

    def __init__(self, n: int = 3, m: int = 5):
        if n < 1 or m < 1 or n > m:
            raise ValueError("Требуется: 1 <= n <= m")

        self.n = n
        self.window = deque(maxlen=m)

    def update(self, detected: bool) -> bool:
        self.window.append(bool(detected))

        return (
            len(self.window) == self.window.maxlen
            and sum(self.window) >= self.n
        )