from html import parser
import os
import sys
import argparse
import meep

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from src.experiments import *


def run():

    meep.Simulation.eps_averaging = False

    # =====================================================
    # CLI arguments
    # =====================================================

    parser = argparse.ArgumentParser(
    description="Run MEEP plasmonic antenna experiments.",
    epilog="""
    Examples:

        python main/run.py --experiment=bowtie_substrate --substrate=Au

        mpirun -np 24 python main/run.py --experiment=bowtie_substrate --substrate=SiO2 --comment="Testing new source position"

        mpirun -np 48 python main/run.py --experiment=bowtie_mir --substrate=Au --antmat=W --empty_cache="results/bowtie__lam-660__gap-6__L-87__T-30__R-5__ant-Au__sub-Au__15/cache/empty/"
        """,
    formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment name"
    )

    parser.add_argument(
        "--substrate",
        default="air",
        help="Substrate material"
    )

    parser.add_argument(
        "--antmat",
        default="Au",
        help="Antenna material"
    )

    parser.add_argument(
        "--comment",
        default=None,
        help="Optional comment stored in experiment.txt"
    )

    parser.add_argument(
        "--empty_cache",
        default=None,
        help="Path to cache/empty directory. If None, run simulation."
    )

    parser.add_argument(
        "--substrate_cache",
        default=None,
        help="Path to cache/substrate directory. If None, run simulation."
    )

    parser.add_argument(
        "--antenna_cache",
        default=None,
        help="Path to cache/antenna directory. If None, run simulation."
    )

    parser.add_argument(
        "--gapsize",
        type=int,
        default=8,
        help="Gap size for antenna in nanometers."
    )

    parser.add_argument(
        "--height",
        type=int,
        default=30,
        help="Height of antenna in nanometers."
    )

    parser.add_argument(
        "--length",
        type=float,
        default=86.6,
        help="Length of antenna in nanometers."
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=500,
        help="Resolution of simulation in px/um."
    )

    parser.add_argument(
        "--substrate_length",
        type=float,
        default=800,
        help="Length of substrate in nanometers."
    )

    parser.add_argument(
        "--substrate_width",
        type=float,
        default=800,
        help="Width of substrate in nanometers."
    )

    parser.add_argument(
        "--substrate_thickness",
        type=float,
        default=100,
        help="Thickness of substrate in nanometers."
    )

    parser.add_argument(
        "--pml",
        type=int,
        default=350,
        help="Thickness of PML in nanometers."
    )

    parser.add_argument(
        "--simtime",
        type=float,
        default=28000,
        help="Simulation time."
    )

    args = parser.parse_args()

    # =====================================================
    # Available experiments
    # =====================================================

    experiments = {
        "bowtie_substrate": bowtie_substrate_experiment,
        "bowtie_substrate_in_PML": bowtie_substrate_in_PML_experiment,
        "bowtie_substrate_Z_in_absorber": bowtie_substrate_Z_in_absorber_experiment,
        "bowtie_lt": bowtie_substrate_experiment_LT,
        "bowtie_mir": bowtie_substrate_experiment_MIR,
        "bowtie_only": bowtie_substrate_ONLY_experiment,
        "redraw": after_hpc_redraw,
        "bowtie_big_substrate": bowtie_big_substrate_experiment,
    }

    if args.experiment not in experiments:

        print("\nAvailable experiments:\n")

        for name in experiments:
            print(f"  {name}")

        raise ValueError(
            f"\nUnknown experiment: {args.experiment}"
        )

    print("=" * 60)
    print(f"Experiment : {args.experiment}")
    print(f"Substrate  : {args.substrate}")
    print(f"Comment    : {args.comment}")
    print("=" * 60)

    experiments[args.experiment](
        args.substrate,
        antenna_material=args.antmat,
        COMMENT=args.comment,
        empty_from_cache=args.empty_cache,
        substrate_from_cache=args.substrate_cache,
        antenna_from_cache=args.antenna_cache,
        gap_size=args.gapsize,
        height=args.height,
        antenna_length=args.length,
        resolution=args.resolution,
        substrate_length=args.substrate_length,
        substrate_width=args.substrate_width,
        substrate_thickness=args.substrate_thickness,
        pml_layer=args.pml,
        simtime=args.simtime,
    )


if __name__ == "__main__":
    run()

    mp.all_wait()

    if mp.am_master():
        print("\nEND\n")
