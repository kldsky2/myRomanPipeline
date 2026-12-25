"""Run the same CLI via python /path/to/myRomanPipeline."""
from roman import main

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
