# Infrastructure data attribution

The derived density layer uses [ESA WorldCover 10 m 2020 v100](https://doi.org/10.5281/zenodo.5571936) by Zanaga et al. (2021), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

Changes in Viserion include selecting class 50 (built-up), counting mapped pixels in 12 by 12 blocks, cropping the regional mosaic, and compressing the count grid. Each cell is 0.001 degree, not a 10 m point-level facility identification. Values are 0 through 144 or 255 when coverage is unavailable. Original tile names and SHA-256 digests are in tiles.json. See the [source data and licensing](https://esa-worldcover.org/en/data-access).
