"""Start the local API and dashboard.

  python -I run_api.py                     serves on 127.0.0.1:8000 (this computer only)
  python -I run_api.py --port 8080         another port
  python -I run_api.py --host 0.0.0.0      reachable from the network. Only do this on a trusted network:
                                           the role header is not authentication, and the data is personal.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.api import make_server  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    base = f"http://{shown}:{server.server_address[1]}"
    print("Dashboard : " + base + "/dashboard")
    print("API health: " + base + "/api/health")
    print("Roles     : " + base + "/api/roles")
    print("Example   : curl -H \"X-Role: hr_committee\" " + base + "/api/quality")
    print("Stop with Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
