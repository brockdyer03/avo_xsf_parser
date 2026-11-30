import numpy as np
from quadrupole import Geometry

from avogadro_xsf_parser.xsf import (
    check_xsf_type,
    read_qe_xsf_chg_dens,
    read_xsf_chg_dens,
)


def test_read_xsf_chg_dens(tmp_path):
    xsf_text = """\
 CRYSTAL
 PRIMVEC
    5.206075585    0.000000000    0.000000000
    0.000000000    5.206075585    0.000000000
    0.000000000    0.000000000    5.206075585
 PRIMCOORD
           3           1
O         2.247075571    2.139725084    2.603037793
H         3.206075574    2.139725084    2.603037793
H         2.000000011    3.066350502    2.603037793
BEGIN_BLOCK_DATAGRID_3D
3D_PWSCF
BEGIN_DATAGRID_3D_UNKNOWN
           4           4           4
  0.000000  0.000000  0.000000
    1.000000    0.000000    0.000000
    0.000000    1.000000    0.000000
    0.000000    0.000000    1.000000
  0.000000E-00  0.100000E-00  0.200000E-00  0.300000E-00
  0.100000E-00  0.200000E-00  0.300000E-00  0.400000E-00
  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00

  0.100000E-00  0.200000E-00  0.300000E-00  0.400000E-00
  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00
  0.400000E-00  0.500000E-00  0.600000E-00  0.700000E-00

  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00
  0.400000E-00  0.500000E-00  0.600000E-00  0.700000E-00
  0.500000E-00  0.600000E-00  0.700000E-00  0.800000E-00

  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00
  0.400000E-00  0.500000E-00  0.600000E-00  0.700000E-00
  0.500000E-00  0.600000E-00  0.700000E-00  0.800000E-00
  0.600000E-00  0.700000E-00  0.800000E-00  0.900000E-00
END_DATAGRID_3D
END_BLOCK_DATAGRID_3D
"""
    xsf_file = tmp_path / "test.xsf"
    xsf_file.write_text(xsf_text)

    geometry = Geometry.from_xsf(xsf_file)
    xsf_type, float_width = check_xsf_type(xsf_file)
    assert xsf_type == "std"
    assert float_width == 14
    chg_dens, num_grid, origin = read_xsf_chg_dens(
        xsf_file, geometry=geometry, float_width=float_width
    )
    assert num_grid == [3, 3, 3]
    np.testing.assert_allclose(origin, np.zeros((3,)))

    ref_chg_dens = np.array(
        [
            [
                [0.0, 0.1, 0.2],
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
            ],
            [
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
            ],
            [
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
                [0.4, 0.5, 0.6],
            ],
        ],
        dtype=np.float64,
    ).flatten()

    np.testing.assert_allclose(chg_dens, ref_chg_dens)


def test_read_xsf(tmp_path):
    xsf_text = """\
 CRYSTAL
 PRIMVEC
    5.206075585    0.000000000    0.000000000
    0.000000000    5.206075585    0.000000000
    0.000000000    0.000000000    5.206075585
 PRIMCOORD
           3           1
O         2.247075571    2.139725084    2.603037793
H         3.206075574    2.139725084    2.603037793
H         2.000000011    3.066350502    2.603037793
"""
    xsf_file = tmp_path / "test.xsf"
    xsf_file.write_text(xsf_text)

    geometry = Geometry.from_xsf(xsf_file)
    xsf_type, float_width = check_xsf_type(xsf_file)
    assert xsf_type == "std"
    assert float_width is None
    chg_dens, num_grid, origin = read_xsf_chg_dens(
        xsf_file, geometry=geometry, float_width=float_width
    )
    assert chg_dens is None
    assert num_grid is None
    assert origin is None


def test_read_qe_xsf_chg_dens(tmp_path):
    xsf_text = """\
 CRYSTAL
 PRIMVEC
    5.206075585    0.000000000    0.000000000
    0.000000000    5.206075585    0.000000000
    0.000000000    0.000000000    5.206075585
 PRIMCOORD
           3           1
O         2.247075571    2.139725084    2.603037793
H         3.206075574    2.139725084    2.603037793
H         2.000000011    3.066350502    2.603037793
BEGIN_BLOCK_DATAGRID_3D
3D_PWSCF
BEGIN_DATAGRID_3D_UNKNOWN
           4           4           4
  0.000000  0.000000  0.000000
    1.000000    0.000000    0.000000
    0.000000    1.000000    0.000000
    0.000000    0.000000    1.000000
  0.000000E-00  0.100000E-00  0.200000E-00  0.300000E-00  0.100000E-00  0.200000E-00
  0.300000E-00  0.400000E-00  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00  0.100000E-00  0.200000E-00
  0.300000E-00  0.400000E-00  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00  0.400000E-00  0.500000E-00
  0.600000E-00  0.700000E-00  0.200000E-00  0.300000E-00  0.400000E-00  0.500000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00  0.400000E-00  0.500000E-00
  0.600000E-00  0.700000E-00  0.500000E-00  0.600000E-00  0.700000E-00  0.800000E-00
  0.300000E-00  0.400000E-00  0.500000E-00  0.600000E-00  0.400000E-00  0.500000E-00
  0.600000E-00  0.700000E-00  0.500000E-00  0.600000E-00  0.700000E-00  0.800000E-00
  0.600000E-00  0.700000E-00  0.800000E-00  0.900000E-00
END_DATAGRID_3D
END_BLOCK_DATAGRID_3D
"""
    xsf_file = tmp_path / "test.xsf"
    xsf_file.write_text(xsf_text)

    geometry = Geometry.from_xsf(xsf_file)
    xsf_type, float_width = check_xsf_type(xsf_file)
    assert xsf_type == "qe"
    assert float_width == 14
    chg_dens, num_grid, origin = read_qe_xsf_chg_dens(xsf_file, geometry=geometry)
    assert num_grid == [3, 3, 3]
    np.testing.assert_allclose(origin, np.zeros((3,)))

    ref_chg_dens = np.array(
        [
            [
                [0.0, 0.1, 0.2],
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
            ],
            [
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
            ],
            [
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
                [0.4, 0.5, 0.6],
            ],
        ],
        dtype=np.float64,
    ).flatten()

    np.testing.assert_allclose(chg_dens, ref_chg_dens)
