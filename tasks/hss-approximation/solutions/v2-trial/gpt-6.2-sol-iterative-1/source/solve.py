"""JSON-lines entry point for the matrix-free HSS solver."""

from hss_client import HSSOracleClient
from portfolio import solve


def main():
    oracle = HSSOracleClient()
    output = solve(oracle.N, oracle.L, oracle.k, oracle.budget,
                   oracle.matvec, oracle.rmatvec)
    oracle.submit(*output)


if __name__ == "__main__":
    main()
