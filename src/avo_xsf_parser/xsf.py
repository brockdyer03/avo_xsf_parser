from __future__ import annotations

import json
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from quadrupole import Geometry


def read_xsf_chg_dens(
    xsf_file: PathLike, geometry: Geometry, float_width: int = 14,
) -> tuple[npt.NDArray, list[int]]:
    """Read in a charge density printed to a ``.xsf`` file.

    Parameters
    ----------
    xsf_file : PathLike
        Path to the xsf file.
    geometry : Geometry
        The geometry read in from the xsf file.
    float_width : int
        The width of a single float in the charge density array.

    Returns
    -------
    charge_density : NDArray of float
        Periodic charge density array.
    num_grid : list[int]
        Dimensions of the periodic FFT grid.
    origin : NDArray of float
        Location of the origin of the grid, in Angstrom.

    Notes
    -----
    Some versions of Quantum ESPRESSO will print out improperly formatted
    XSF files with a fixed number of columns (6). If your file is formatted in
    this manner, please use ``read_qe_xsf_chg_dens()``.
    """
    with open(xsf_file, "rb") as xsf:
        # Skip over atomic coordinate information
        while True:
            line = next(xsf)
            if line.strip().upper().startswith(b"BEGIN_DATAGRID_3D"):
                break
            elif line == "":
                return None, None, None

        # Pull size of FFT Grid
        num_grid = [int(i) for i in next(xsf).strip().split()]

        # Indices of periodic grid
        periodic_limit_0 = num_grid[0] - 1
        periodic_limit_1 = num_grid[1] - 1
        periodic_limit_2 = num_grid[2] - 1

        origin = list(map(float, next(xsf).strip().split()))

        # Skip over misc. XSF data
        for _ in range(3):
            next(xsf)

        # Allocate memory for charge density array
        charge_density = np.empty(
            (periodic_limit_0, periodic_limit_1, periodic_limit_2),
            dtype=np.float64,
        )

        a = range(periodic_limit_0)
        b = range(periodic_limit_1)
        c = range(periodic_limit_2)
        new_block_seek = (float_width * num_grid[1]) + 2
        jump = float_width + 1
        for k in c:
            for j in b:
                for i in a:
                    charge_density[i, j, k] = xsf.read(float_width)
                xsf.seek(jump, 1)
            xsf.seek(new_block_seek, 1)

    num_grid = [periodic_limit_0, periodic_limit_1, periodic_limit_2]

    return charge_density.flatten(), num_grid, origin


def read_qe_xsf_chg_dens(
    xsf_file: PathLike, geometry: Geometry
) -> tuple[npt.NDArray, list[int]]:
    """Read in a charge density printed to a .xsf file from Quantum ESPRESSO.
    The format of the 3D datagrids in these files is likely 6 columns
    of 14 character-wide floats in scientific notation.

    See Notes for more information.

    Parameters
    ----------
    xsf_file : PathLike
        Path to the xsf file
    geometry : Geometry
        The geometry read in from the xsf file using `Geometry.from_xsf(xsf_file)`

    Returns
    -------
    charge_density : npt.NDArray
        Periodic charge density array
    num_grid : list[int]
        Dimensions of the periodic FFT grid

    Notes
    -----
    Quantum ESPRESSO's XSF file printing function can 3D datagrids as such:
    ```
     -0.392840E-09 -0.149670E-07  0.214633E-07  0.717518E-08  0.329430E-08 -0.206751E-08
     -0.252490E-07  0.177142E-07 -0.148764E-07 -0.124661E-07  0.140800E-07  0.276495E-08
      0.942259E-08 -0.133735E-07  0.287519E-08  0.250672E-08 -0.103057E-07 -0.753327E-10
      ...
    ```
    If your file does not have this format, please try ``read_xsf_chg_dens()`` instead.
    """
    with open(xsf_file, "rb") as xsf:
        # Skip over atomic coordinate information
        for _ in range(7 + len(geometry) + 3):
            next(xsf)

        # Pull size of FFT Grid
        num_grid = [int(i) for i in next(xsf).strip().split()]

        # Assign to variable to reduce indexing in loop
        n_grid_0 = num_grid[0]

        # Indices of periodic grid
        periodic_limit_0 = num_grid[0] - 1
        periodic_limit_1 = num_grid[1] - 1
        periodic_limit_2 = num_grid[2] - 1

        origin = list(map(float, next(xsf).strip().split()))

        # Skip over misc. XSF data
        for _ in range(3):
            next(xsf)

        # Allocate memory for charge density array
        charge_density = np.empty(
            (periodic_limit_0, periodic_limit_1, periodic_limit_2),
            dtype=np.float64,
        )

        a = range(periodic_limit_0)
        b = range(periodic_limit_1)
        c = range(periodic_limit_2)

        index = 0
        for k in c:
            for j in b:
                for i in a:
                    index += 1
                    charge_density[i,j,k] = xsf.read(14 + (index % 6 == 0))
                index += 1
                xsf.seek(14 + (index % 6 == 0), 1)
            xsf.seek((14 * n_grid_0) + ((n_grid_0 + (index % 6)) // 6), 1)
            index += n_grid_0

    num_grid = [periodic_limit_0, periodic_limit_1, periodic_limit_2]

    return charge_density.flatten(), num_grid, origin


def check_xsf_type(
    xsf_file: PathLike
) -> tuple[
    Literal["std", "qe"],
    int | None,
    Literal["fromFile", "electronDensity"]
]:
    cube_type = "fromFile"
    with open(xsf_file, "rb") as xsf:
        found_datagrid = False
        while not found_datagrid:
            try:
                line = next(xsf)
            except StopIteration:
                return "std", None, cube_type
            if line.strip().upper().startswith(b"BEGIN_DATAGRID_3D"):
                found_datagrid = True
            if line.strip().upper().startswith(b"3D_PWSCF"):
                cube_type = "electronDensity"

        num_grid = [float(i) for i in next(xsf).strip().split()]

        for _ in range(4):
            next(xsf)

        line = next(xsf).strip().split()
        if len(line) > 0:
            num = str(line[0], encoding="utf-8").strip()
            num_len = len(num)
            float_width = num_len + 1 if num.startswith("-") else num_len + 2

        if len(line) != 6 and len(line) in num_grid:
            return "std", float_width, cube_type
        elif len(line) == 6 and len(line) not in num_grid:
            return "qe", float_width, cube_type
        else:
            i = 0
            found_empty = False
            while i < num_grid[2] + 1 and not found_empty:
                line = next(xsf).strip()
                if line == "":
                    found_empty = True
                i += 1
            if found_empty:
                return "std", float_width, cube_type
            else:
                return "qe", float_width, cube_type
    # Default to standard XSF format.
    return "std", float_width, cube_type


# Courtesy of https://github.com/matterhorn103/easyxtb/blob/main/src/easyxtb/format.py
def _flatten_arrays(data: dict) -> dict:
    """Turn any lists of simple items (not dicts or lists) into strings."""
    if isinstance(data, list):
        # Turn simple lists into flat strings
        if all(not isinstance(i, (dict, list)) for i in data):
            return json.dumps(data)
        # Recursively flatten any nested lists
        else:
            items = [_flatten_arrays(i) for i in data]
            return items
    elif isinstance(data, dict):
        # Recursively flatten all entries
        new = {k: _flatten_arrays(v) for k, v in data.items()}
        return new
    else:
        return data


def xsf_to_cjson(xsf: Path) -> str:
    cjson = {
        "atoms": {
            "coords": {
                "3d": [],
                "3dFractional": []
            },
            "elements": {
                "number": []
            }
        },
        "chemicalJson": 1,
        "name": "",
        "properties": {
            "fileName": "",
            "totalCharge": 0,
            "totalSpinMultiplicity": 1
        },
        "unitCell": {
            "cellVectors": [],
            "hallNumber": 0,
            "spaceGroup": "",
        }
    }

    geometry = Geometry.from_xsf(xsf)

    elements = [element.number for element in geometry.elements]

    cjson["atoms"]["elements"]["number"] = elements

    coords = geometry.coordinates
    fractional_coords = np.dot(coords, np.linalg.inv(geometry.lat_vec))

    cjson["atoms"]["coords"]["3d"] = coords.flatten().tolist()
    cjson["atoms"]["coords"]["3dFractional"] = fractional_coords.flatten().tolist()

    xsf_type, float_width, cube_type = check_xsf_type(xsf)
    if float_width is not None:
        match xsf_type:
            case "std":
                chg_dens, num_grid, origin = read_xsf_chg_dens(xsf, geometry, float_width)
            case "qe":
                chg_dens, num_grid, origin = read_qe_xsf_chg_dens(xsf, geometry)

        if not (chg_dens is None or num_grid is None or origin is None):
            spacing = [float(geometry.lat_vec[i,i] / (num_grid[i])) for i in range(3)]
            cjson["cube"] = {
                "dimensions": [],
                "name": "",
                "origin": [],
                "scalars": [],
                "spacing": [],
                # "type": cube_type,  # There appears to be a bug with other cube types...
                "type": "fromFile",
            }
            cjson["cube"]["dimensions"] = num_grid
            cjson["cube"]["name"] = xsf.name
            cjson["cube"]["origin"] = origin
            cjson["cube"]["scalars"] = chg_dens.tolist()
            cjson["cube"]["spacing"] = spacing

    cjson["name"] = xsf.name[:-4]

    cjson["unitCell"]["cellVectors"] = geometry.lat_vec.flatten().tolist()

    return cjson
