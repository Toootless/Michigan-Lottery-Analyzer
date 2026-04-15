"""
MLA4 - Michigan Lottery Analyzer (renamed entrypoint)

This entrypoint executes the legacy Streamlit app defined in
MichiganLotteryAnalyzer.py. The original file did not expose a main()
function, so we execute its top-level code via runpy.
"""

import sys
import MichiganLotteryAnalyzer

def main():
    try:
        MichiganLotteryAnalyzer.main()
    except Exception as e:
        print("Failed to execute MichiganLotteryAnalyzer:", e, file=sys.stderr)
        raise

if __name__ == "__main__":
    main()
