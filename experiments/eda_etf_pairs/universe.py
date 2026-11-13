"""The pair universe, fixed before looking at any result. (leg Y, leg X, tier)

Tier A  same index, different issuer: an arbitrage bound (creation/redemption) holds them together.
Tier B  same asset class, different recipe: no bound; the gap is weighting / rolling differences.
Tier C  economically linked, different assets: the textbook pairs (incl. the Kalman paper book).
"""
PAIRS = [
    # A: same index
    ("SPY", "IVV", "A"), ("GLD", "IAU", "A"), ("SLV", "SIVR", "A"), ("IWM", "VTWO", "A"), ("AGG", "BND", "A"),
    # B: same asset class, different recipe
    ("XLE", "VDE", "B"), ("XLK", "VGT", "B"), ("XLF", "VFH", "B"), ("XLV", "VHT", "B"), ("XLP", "VDC", "B"),
    ("XLU", "VPU", "B"), ("XLI", "VIS", "B"), ("XLB", "VAW", "B"), ("XLY", "VCR", "B"), ("IYR", "VNQ", "B"),
    ("SMH", "SOXX", "B"), ("KRE", "KBE", "B"), ("ITB", "XHB", "B"), ("XOP", "IEO", "B"), ("IBB", "XBI", "B"),
    ("HYG", "JNK", "B"), ("EFA", "VEA", "B"), ("EEM", "VWO", "B"), ("GSG", "DBC", "B"), ("DBC", "DJP", "B"),
    ("GDX", "GDXJ", "B"),
    # C: economically linked
    ("EWA", "EWC", "C"), ("GLD", "GDX", "C"), ("USO", "BNO", "C"), ("XOM", "CVX", "C"), ("KO", "PEP", "C"),
    ("V", "MA", "C"), ("UNP", "CSX", "C"), ("HD", "LOW", "C"), ("LUV", "JBLU", "C"), ("GS", "MS", "C"), ("JPM", "BAC", "C"),
]

# Round-trip cost per leg as a fraction of notional = one full quoted spread (half at entry, half at exit), in a stated
# tier, not estimated: 1 bp for the most liquid funds, 3 bp liquid, 8 bp thinner funds, 2 bp large-cap stocks, 6 bp JBLU.
SPREAD_BP = {**{t: 1 for t in "SPY IVV GLD IWM AGG XLE XLK XLF XLV XLP XLU XLI XLB XLY EFA EEM HYG GDX SLV USO".split()},
             **{t: 3 for t in "IAU BND VNQ IYR SMH KRE XBI IBB JNK VEA VWO XOP GDXJ VTWO SOXX".split()},
             **{t: 8 for t in "SIVR VDE VGT VFH VHT VDC VPU VIS VAW VCR KBE ITB XHB IEO GSG DBC DJP BNO EWA EWC".split()},
             **{t: 2 for t in "XOM CVX KO PEP V MA UNP CSX HD LOW GS MS JPM BAC LUV".split()}, "JBLU": 6}
