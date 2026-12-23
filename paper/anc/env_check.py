"""Report the interpreter and optional libraries for Appendix B."""
import sys
print(sys.version)
try:
    import numpy
    print("numpy", numpy.__version__)
except Exception as e:
    print("no numpy", e)
try:
    import scipy
    print("scipy", scipy.__version__)
except Exception as e:
    print("no scipy", e)
