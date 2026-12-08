import sys

if __name__ == "__main__":
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
        from slsn_pipeline.legacy import legacy_main
        legacy_main()
    else:
        from slsn_pipeline.pipeline import main_v13
        main_v13()
