# cortech
A suite of tools for cortical layer placement and analysis.

## Installation From Source

This package compiles some CGAL functions. If meson cannot find CGAL >= 6.2 through pkg-config, it downloads the header-only CGAL library using the [wrap](subprojects/cgal.wrap) in `subprojects/`. Eigen is handled the same way. Boost >= 1.74, GMP and MPFR must be installed beforehand.

On macOS

    brew install boost gmp mpfr pkg-config
    pip install .

On Debian/Ubuntu

    sudo apt install libboost-dev libgmp-dev libmpfr-dev pkg-config
    pip install .

### Using Conda
If you are using `conda` to manage build dependencies, then start by running the following script to generate the necessary pkg config files

    python tools/generate_pkgs.py

This will generate pkg files for Boost, CGAL, Eigen, and TBB (TBB already exists but we want to include tbbmalloc in addition to tbb) and save them in `$CONDA_PREFIX/lib/pkgconfig` which is where conda stores its pkg config files (an alternative output directory can also be specified).

**Note** This path probably needs to be adjusted on windows!

You must also install pkg-config from conda as pkg-config provided by the system (e.g., in /bin/) will not search this particular directory

    conda install pkg-config

Next, for an editable (developer) installation, use

    pip install --no-build-isolation --no-deps -e .
