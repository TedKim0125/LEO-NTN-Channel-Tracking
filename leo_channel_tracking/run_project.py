"""Run the Figure 1 channel NMSE and bit error rate experiment."""
import argparse

from .doppler_aided.exp_core import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['core'], default='core', help='Only the core experiment is available.')
    parser.add_argument('--mode', choices=['quick', 'full'], default='full',
                        help='100 or 1,000 frames per SNR (default: full).')
    parser.add_argument('--backend', choices=['openntn_cdl', 'paper2_analytic'], default='openntn_cdl')
    parser.add_argument('--device', default='cpu', help='cpu, auto or cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run(args.mode, args.device, args.backend, args.seed)


if __name__ == '__main__':
    main()
