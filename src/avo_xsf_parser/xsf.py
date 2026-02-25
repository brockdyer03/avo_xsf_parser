from __future__ import annotations
from pathlib import Path
from os import PathLike
from enum import Enum
import json
import numpy as np
import numpy.typing as npt


class Element(Enum):
    """Enumeration of atomic symbols and numbers to provide a consistent
    internal API, and to provide easy parsing.
    """

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, int):
            if value > 118:
                raise ValueError(
                    "There are only 118 elements!\n"
                   f"If you want Element {value}, go get a particle accelerator!"
                )
            elif value < 1:
                raise ValueError("Elements begin numbering at 1!")
        elif not isinstance(value, str):
            raise TypeError(
                f"Type {type(value)} is not a valid element identifier!"
            )
        else:
            val_title = value.title()
            for element in cls:
                if val_title == element.name:
                    return element
                else:
                    continue
            raise ValueError(
                f"Could not find element belonging to string {value}!"
            )

    # Alias these for clearer code later on
    @property
    def number(self):
        return self.value

    @property
    def symbol(self):
        return self.name

    H  = 1
    He = 2
    Li = 3
    Be = 4
    B  = 5
    C  = 6
    N  = 7
    O  = 8
    F  = 9
    Ne = 10
    Na = 11
    Mg = 12
    Al = 13
    Si = 14
    P  = 15
    S  = 16
    Cl = 17
    Ar = 18
    K  = 19
    Ca = 20
    Sc = 21
    Ti = 22
    V  = 23
    Cr = 24
    Mn = 25
    Fe = 26
    Co = 27
    Ni = 28
    Cu = 29
    Zn = 30
    Ga = 31
    Ge = 32
    As = 33
    Se = 34
    Br = 35
    Kr = 36
    Rb = 37
    Sr = 38
    Y  = 39
    Zr = 40
    Nb = 41
    Mo = 42
    Tc = 43
    Ru = 44
    Rh = 45
    Pd = 46
    Ag = 47
    Cd = 48
    In = 49
    Sn = 50
    Sb = 51
    Te = 52
    I  = 53
    Xe = 54
    Cs = 55
    Ba = 56
    La = 57
    Ce = 58
    Pr = 59
    Nd = 60
    Pm = 61
    Sm = 62
    Eu = 63
    Gd = 64
    Tb = 65
    Dy = 66
    Ho = 67
    Er = 68
    Tm = 69
    Yb = 70
    Lu = 71
    Hf = 72
    Ta = 73
    W  = 74
    Re = 75
    Os = 76
    Ir = 77
    Pt = 78
    Au = 79
    Hg = 80
    Tl = 81
    Pb = 82
    Bi = 83
    Po = 84
    At = 85
    Rn = 86
    Fr = 87
    Ra = 88
    Ac = 89
    Th = 90
    Pa = 91
    U  = 92
    Np = 93
    Pu = 94
    Am = 95
    Cm = 96
    Bk = 97
    Cf = 98
    Es = 99
    Fm = 100
    Md = 101
    No = 102
    Lr = 103
    Rf = 104
    Db = 105
    Sg = 106
    Bh = 107
    Hs = 108
    Mt = 109
    Ds = 110
    Rg = 111
    Cn = 112
    Nh = 113
    Fl = 114
    Mc = 115
    Lv = 116
    Ts = 117
    Og = 118

ElementLike = Element | str | int

class Atom:
    """Class containing the information of a single atom.

    Parameters
    ----------
    element : ElementLike
        The atomic symbol/number, or a member of the ``Element`` enum.
    xyz : ArrayLike of float with length 3
        The x-, y-, and z-coordinates of the atom in Ångstrom.

    Attributes
    ----------
    element : Element
        A member of the ``Element`` enum.
    xyz : NDArray of float with size 3
        The x-, y-, and z-coordinates of the atom in Ångstrom.
    """

    def __init__(
        self,
        element: ElementLike,
        xyz: npt.ArrayLike,
    ):
        self.element = Element(element)
        self.xyz = np.array(xyz, dtype=np.float64)


class Geometry:
    """Class storing the geometric parameters of a molecular geometry or
    crystal structure. All quantities should be in Ångstrom.

    Parameters
    ----------
    atoms : list[Atom]
        The atoms in the geometry.
    lat_vec : ArrayLike of float with shape (3,3), optional
        The lattice vectors of the geometry.

    Attributes
    ----------
    atoms : list[Atom]
        The atoms in the geometry.
    lat_vec : NDArray of float with shape (3,3), optional
        The primitive lattice vectors of the geometry,
    """

    bohr_to_angstrom = 0.529177210544

    def __init__(
        self,
        atoms: list[Atom],
        lat_vec: npt.ArrayLike | None = None,
    ):
        self.atoms   = atoms
        self.lat_vec = np.array(lat_vec, dtype=float) if lat_vec is not None else None


    @property
    def coordinates(self) -> npt.NDArray:
        """Get an array of the coordinates with shape (``N``,3) where
        `N` is the number of atoms (``len(self)``).
        """
        return np.array([i.xyz for i in self.atoms])

    @property
    def elements(self) -> list[Element]:
        """Get a list of each element in ``self``."""
        return [i.element for i in self.atoms]


    @classmethod
    def from_xsf(cls, file: PathLike):
        """Read in the crystallographic information from an XSF file."""
        with open(file, "r") as xsf:

            # Pulls in the lines that contain the primitive lattice vectors and the line containing the number of atoms.
            crystal_info = [next(xsf) for _ in range(7)]

            # Extract the lattice vectors
            lat_vec = np.array(
                [line.strip().split() for line in crystal_info[2:5]],
                dtype=np.float64,
            )

            # Pull the number of atoms
            num_atoms = int(crystal_info[-1].split()[0])

            # Read in all of the atoms and turn it into a list of Atom objects
            atoms = [next(xsf).strip().split() for _ in range(num_atoms)]
            atoms = [
                Atom(
                    element=atom[0],
                    xyz=np.array([float(i) for i in atom[1:4]])
                )
                for atom in atoms
            ]

        return cls(atoms, lat_vec)


    def __iter__(self):
        yield from self.atoms


    def __len__(self):
        return len(self.atoms)


def read_xsf_chg_dens(
    xsf_file: PathLike, geometry: Geometry
) -> tuple[npt.NDArray, list[int]]:
    """Read in a charge density printed to a .xsf file.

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
    origin : 

    Note
    ----
    Some versions of Quantum ESPRESSO will print out improperly formatted
    XSF files with a fixed number of columns (6). If your file is formatted in
    this manner, please use ``read_qe_xsf_chg_dens()``.
    """
    with open(xsf_file, "rb") as xsf:
        # Skip over atomic coordinate information
        for _ in range(7 + len(geometry) + 3):
            next(xsf)

        # Pull size of FFT Grid
        num_grid = [int(i) for i in next(xsf).strip().split()]

        # Indices of periodic grid
        periodic_limit_0 = num_grid[0] - 1
        periodic_limit_1 = num_grid[1] - 1
        periodic_limit_2 = num_grid[2] - 1

        origin = np.array(next(xsf).strip().split(), dtype=np.float64)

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
        new_block_seek = (14 * num_grid[1]) + 2
        for k in c:
            for j in b:
                for i in a:
                    charge_density[i,j,k] = xsf.read(14)
                #end for i
                xsf.seek(15, 1)
            #end for j
            xsf.seek(new_block_seek, 1)
        #end for k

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
        while True:
            line = next(xsf)
            if line.strip().startswith("BEGIN_DATAGRID_3D"):
                break

        # Pull size of FFT Grid
        num_grid = [int(i) for i in next(xsf).strip().split()]

        # Assign to variable to reduce indexing in loop
        n_grid_0 = num_grid[0]

        # Indices of periodic grid
        periodic_limit_0 = num_grid[0] - 1
        periodic_limit_1 = num_grid[1] - 1
        periodic_limit_2 = num_grid[2] - 1

        origin = np.array(next(xsf).strip().split(), dtype=np.float64)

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
                #end for i
                index += 1
                xsf.seek(14 + (index % 6 == 0), 1)
            #end for j
            xsf.seek((14 * n_grid_0) + ((n_grid_0 + (index % 6)) // 6), 1)
            index += n_grid_0
        #end for k

    num_grid = [periodic_limit_0, periodic_limit_1, periodic_limit_2]

    return charge_density.flatten(), num_grid, origin


def check_xsf_type(xsf_file: PathLike, geometry: Geometry) -> str:
    with open(xsf_file, "rb") as xsf:
        found_datagrid = False
        while not found_datagrid:
            line = next(xsf)
            if line.strip().startswith("BEGIN_DATAGRID_3D"):
                found_datagrid = True
        
        num_grid = [float(i) for i in next(xsf).strip().split()]

        for _ in range(4):
            next(xsf)

        line = next(xsf).strip().split()
        if len(line) != 6 and len(line) in num_grid:
            return "std"
        elif len(line) == 6 and len(line) not in num_grid:
            return "qe"
        else:
            i = 0
            found_empty = False
            while i < num_grid[2] + 1 and not found_empty:
                line = next(xsf).strip()
                if line == "":
                    found_empty = True
                i += 1
            if found_empty:
                return "std"
            else:
                return "qe"
    # Default to standard XSF format.
    return "std"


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
    

def xsf_to_cjson(xsf: Path, output_name: str):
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
        "cube": {
            "dimensions": [],
            "name": "",
            "origin": [],
            "scalars": [],
            "spacing": [],
            "type": "fromFile"
        },
        "name": "",
        "properties": {
            "fileName": "",
            "totalCharge": 0,
            "totalSpinMultiplicity": 1
        },
        "unitCell": {
            "cellVectors": [],
            "hallNumber": 0,
            "spaceGroup": ""
        }
    }

    geometry = Geometry.from_xsf(xsf_file=xsf)

    elements = [element.number for element in geometry.elements]

    cjson["atoms"]["elements"]["number"] = elements

    coords = geometry.coordinates
    fractional_coords = np.dot(coords, np.linalg.inv(geometry.lat_vec))

    cjson["atoms"]["coords"]["3d"] = coords.flatten().tolist()
    cjson["atoms"]["coords"]["3dFractional"] = fractional_coords.flatten().tolist()

    xsf_type = check_xsf_type(xsf, geometry)
    match xsf_type:
        case "std":
            chg_dens, num_grid, origin = read_xsf_chg_dens(xsf, geometry)
        case "qe":
            chg_dens, num_grid, origin = read_qe_xsf_chg_dens(xsf, geometry)

    spacing = [float(geometry.lat_vec[i,i] / (num_grid[i] - 1)) for i in range(3)]

    cjson["cube"]["dimensions"] = [i - 1 for i in num_grid]
    cjson["cube"]["name"] = xsf.name
    cjson["cube"]["origin"] = origin
    cjson["cube"]["scalars"] = chg_dens.tolist()
    cjson["cube"]["spacing"] = spacing

    cjson["name"] = xsf.name[:-4]

    cjson["unitCell"]["cellVectors"] = geometry.lat_vec.flatten().tolist()

    cjson = _flatten_arrays(cjson)

    cjson_string = (
        json.dumps(cjson, indent=4).replace('"[', "[").replace(']"', "]")
    )
    cjson_string = cjson_string.replace(r"\"", '"')
    return cjson_string


def cjson_to_xsf(xsf: Path, output_name: str):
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
        "cube": {
            "dimensions": [],
            "name": "",
            "origin": [],
            "scalars": [],
            "spacing": [],
            "type": "fromFile"
        },
        "name": "",
        "properties": {
            "fileName": "",
            "totalCharge": 0,
            "totalSpinMultiplicity": 1
        },
        "unitCell": {
            "cellVectors": [],
            "hallNumber": 0,
            "spaceGroup": ""
        }
    }

    geometry = Geometry.from_xsf(xsf_file=xsf)

    elements = [element.number for element in geometry.elements]

    cjson["atoms"]["elements"]["number"] = elements

    coords = geometry.coordinates
    fractional_coords = np.dot(coords, np.linalg.inv(geometry.lat_vec))

    cjson["atoms"]["coords"]["3d"] = coords.flatten().tolist()
    cjson["atoms"]["coords"]["3dFractional"] = fractional_coords.flatten().tolist()

    xsf_type = check_xsf_type(xsf, geometry)
    match xsf_type:
        case "std":
            chg_dens, num_grid, origin = read_xsf_chg_dens(xsf, geometry)
        case "qe":
            chg_dens, num_grid, origin = read_qe_xsf_chg_dens(xsf, geometry)

    spacing = [float(geometry.lat_vec[i,i] / (num_grid[i] - 1)) for i in range(3)]

    cjson["cube"]["dimensions"] = [i - 1 for i in num_grid]
    cjson["cube"]["name"] = xsf.name
    cjson["cube"]["origin"] = origin
    cjson["cube"]["scalars"] = chg_dens.tolist()
    cjson["cube"]["spacing"] = spacing

    cjson["name"] = xsf.name[:-4]

    cjson["unitCell"]["cellVectors"] = geometry.lat_vec.flatten().tolist()

    cjson = _flatten_arrays(cjson)

    cjson_string = (
        json.dumps(cjson, indent=4).replace('"[', "[").replace(']"', "]")
    )
    cjson_string = cjson_string.replace(r"\"", '"')
    return cjson_string

