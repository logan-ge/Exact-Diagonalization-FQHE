from model import clean, partition
from spatial import potential
from sweep import sweep

if __name__ == "__main__":
    B, H = clean(10, full=True)
    make = potential(10, B)
    grid = partition(B, 10)
    sweep("full10", 20, [0.005, 0.03, 0.1, 0.3], grid, H, make, 3101000)
