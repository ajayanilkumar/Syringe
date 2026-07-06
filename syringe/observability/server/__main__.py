"""Launch the observability server: python -m syringe.observability.server"""
import argparse

import uvicorn


def main():
    ap = argparse.ArgumentParser(description="Syringe observability server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8848)
    ap.add_argument("--db", default=None, help="path to observability.db")
    args = ap.parse_args()

    if args.db:
        import os
        os.environ["SYRINGE_OBSERVABILITY_DB"] = args.db

    # import here so the env override applies to the module-level app
    from .app import create_app
    app = create_app(args.db)
    print(f"Syringe observability API: http://{args.host}:{args.port}/api/sessions")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
