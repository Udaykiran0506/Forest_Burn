from pyproj import Transformer


def get_center_coordinates(
    xmin,
    ymin,
    xmax,
    ymax,
    crs
):
    """
    Convert raster center point
    from projected CRS to Lat/Lon
    """

    try:

        center_x = (
            xmin + xmax
        ) / 2

        center_y = (
            ymin + ymax
        ) / 2

        transformer = Transformer.from_crs(
            crs,
            "EPSG:4326",
            always_xy=True
        )

        lon, lat = transformer.transform(
            center_x,
            center_y
        )

        return {

            "latitude":
            round(lat, 6),

            "longitude":
            round(lon, 6)

        }

    except Exception as e:

        print(
            "Geo Conversion Error:",
            e
        )

        return {

            "latitude": 0,

            "longitude": 0

        }