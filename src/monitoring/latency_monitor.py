
from time import perf_counter
from collections import defaultdict
import json
from pathlib import Path


class LatencyMonitor:

    def __init__(self):
        self.measurements = defaultdict(list)

    def start(self):
        return perf_counter()

    def stop(self, name, start_time):
        elapsed = (perf_counter() - start_time) * 1000
        self.measurements[name].append(elapsed)

    def get_statistics(self):
        results = {}

        for name, values in self.measurements.items():

            sorted_values = sorted(values)

            count = len(sorted_values)
            p95_index = int(0.95 * (count - 1))

            results[name] = {
                "average_ms": sum(values) / count,
                "p95_ms": sorted_values[p95_index],
                "max_ms": max(values),
                "count": count
            }

        return results

    def save(self, file_path):
        results = self.get_statistics()

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                ensure_ascii=False,
                indent=4
            )

    def print_statistics(self):

        results = self.get_statistics()

        print("\n===== LATENCY BENCHMARK =====")

        for name, stats in results.items():

            print(f"\n{name}")
            print(f"Среднее: {stats['average_ms']:.2f} мс")
            print(f"P95: {stats['p95_ms']:.2f} мс")
            print(f"Максимум: {stats['max_ms']:.2f} мс")
            print(f"Количество измерений: {stats['count']}")


    def add(self, name, elapsed_ms):
        self.measurements[name].append(elapsed_ms)
