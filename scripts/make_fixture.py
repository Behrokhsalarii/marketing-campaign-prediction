"""Generate the deterministic schema-identical synthetic fixture."""

from mkt.data import fixture

if __name__ == "__main__":
    frame = fixture()
    print(f"Generated {len(frame)} synthetic rows; {int(frame.Response.sum())} positives.")
