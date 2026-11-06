"""Print the volumes, source position and resolution of a setup.

Examples
--------
    python scripts/describe_setup.py nai2x2_747E
    python scripts/describe_setup.py csi_747E
"""

import argparse

from albedo import load_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setup", help="setup name in configs/setups")
    args = parser.parse_args()

    s = load_setup(args.setup)
    print(f"Setup: {s.name}\n")
    print(f"{'volume':12s} {'material':8s} {'r (cm)':>7s} {'z_min':>8s} {'z_max':>8s}")
    for v in s.volumes:
        print(f"{v.name:12s} {str(v.material):8s} {v.radius:7.2f} {v.z_min:8.2f} {v.z_max:8.2f}")

    detector = s.volumes[s.volume_index("detector")]
    print(f"\nsource z = {s.source[2]:.2f} cm "
          f"({s.source[2] - detector.z_max:.2f} cm above the crystal face)")
    if s.resolution is not None:
        r = s.resolution
        print(f"resolution: FWHM(E) = {r.a} sqrt(E) + {r.b} E  "
              f"->  {100 * r.relative(661.657):.2f} % at 662 keV")


if __name__ == "__main__":
    main()
