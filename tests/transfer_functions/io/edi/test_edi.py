# -*- coding: utf-8 -*-
"""
Created on Fri Dec  3 11:42:55 2021

@author: jpeacock
"""

import numpy as np

# =============================================================================
#
# =============================================================================
import pytest
from loguru import logger
from pydantic import HttpUrl

from mt_metadata import TF_EDI_CGG
from mt_metadata.transfer_functions import TF
from mt_metadata.transfer_functions.io.edi import EDI
from mt_metadata.transfer_functions.io.edi.metadata import EMeasurement, HMeasurement
from mt_metadata.utils.validators import validate_doi


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture(scope="module")
def e_measurement_data():
    """Fixture to provide EMeasurement test data."""
    return {
        "id": 14.001,
        "azm": 0,
        "chtype": "EX",
        "x": -50.0,
        "y": 0.0,
        "x2": 50.0,
        "y2": 0.0,
    }


@pytest.fixture(scope="module")
def e_measurement_azm_data():
    """Fixture to provide EMeasurement azimuth test data."""
    return {
        "id": 14.001,
        "azm": 0,
        "chtype": "EX",
        "x": -50.0,
        "y": 0.0,
        "x2": 50.0,
        "y2": 10.0,
    }


@pytest.fixture(scope="module")
def h_measurement_data():
    """Fixture to provide HMeasurement test data."""
    return {
        "id": 12.001,
        "chtype": "HY",
        "x": 0.0,
        "y": 0.0,
        "azm": 90,
    }


@pytest.fixture(scope="module")
def edi_after_frequency_assert():
    """Fixture to create EDI object after asserting descending frequency."""
    edi = EDI()
    nf = 7
    edi.frequency = np.logspace(-3, 3, nf)
    z = np.arange(nf * 4).reshape((nf, 2, 2))
    t = np.arange(nf * 2).reshape((nf, 1, 2))
    edi.z = z.copy()
    edi.z_err = z.copy()
    edi.t = t.copy()
    edi.t_err = t.copy()

    # Store original arrays before transformation
    original_z = z.copy()
    original_t = t.copy()

    # Apply the frequency assertion
    edi._assert_descending_frequency()

    return {"edi": edi, "original_z": original_z, "original_t": original_t}


# =============================================================================
# EMeasurement Tests
# =============================================================================
class TestEMeasurement:
    """Test EMeasurement class functionality."""

    def test_attributes(self, e_measurement_data):
        """Test EMeasurement attributes."""
        ex = EMeasurement(**e_measurement_data)

        for k, v in e_measurement_data.items():
            actual = getattr(ex, k)
            if isinstance(v, (float, int)):
                assert (
                    abs(actual - v) < 1e-10
                ), f"Attribute {k} mismatch: expected {v}, got {actual}"
            else:
                assert (
                    actual == v
                ), f"Attribute {k} mismatch: expected {v}, got {actual}"


class TestEMeasurementAZM:
    """Test EMeasurement azimuth calculation."""

    def test_azimuth_calculation(self, e_measurement_azm_data):
        """Test EMeasurement azimuth calculation."""
        ex = EMeasurement(**e_measurement_azm_data)

        for k, v in e_measurement_azm_data.items():
            actual = getattr(ex, k)
            if k != "azm":
                assert (
                    actual == v
                ), f"Attribute {k} mismatch: expected {v}, got {actual}"
            else:
                expected = 5.7105931374996
                assert (
                    abs(actual - expected) < 1e-10
                ), f"Azimuth mismatch: expected {expected}, got {actual}"


# =============================================================================
# HMeasurement Tests
# =============================================================================
class TestHMeasurement:
    """Test HMeasurement class functionality."""

    def test_attributes(self, h_measurement_data):
        """Test HMeasurement attributes."""
        hy = HMeasurement(**h_measurement_data)

        for k, v in h_measurement_data.items():
            actual = getattr(hy, k)
            assert actual == v, f"Attribute {k} mismatch: expected {v}, got {actual}"


# =============================================================================
# Descending Frequency Tests
# =============================================================================
class TestAssertDescendingFrequency:
    """Test assert descending frequency functionality."""

    @pytest.mark.parametrize("array_type", ["z", "z_err", "t", "t_err"])
    def test_array_reversal(self, edi_after_frequency_assert, array_type):
        """Test that arrays are properly reversed when asserting descending frequency."""
        data = edi_after_frequency_assert
        edi = data["edi"]
        actual_array = getattr(edi, array_type)

        if array_type.startswith("z"):
            original_array = data["original_z"]
        else:
            original_array = data["original_t"]

        expected_array = original_array[::-1]

        assert np.allclose(
            expected_array, actual_array
        ), f"{array_type} array not properly reversed"


class TestSurveyMetadataDoiHandling:
    """Test mapping survey DOI keys to DOI or URL fields."""

    @pytest.mark.parametrize(
        "value, expected_field",
        [
            ("https://doi.org/10.1234/test", "citation_dataset.doi"),
            ("10.1234/test", "citation_dataset.doi"),
            ("doi:10.1234/test", "citation_dataset.doi"),
            ("https://example.com/dataset", "citation_dataset.url"),
            (HttpUrl("https://doi.org/10.1234/test"), "citation_dataset.doi"),
            (HttpUrl("https://example.com/dataset"), "citation_dataset.url"),
        ],
    )
    def test_survey_doi_values_map_to_expected_field(self, value, expected_field):
        edi = EDI()
        edi.Info.info_dict["survey.citation_dataset.doi"] = value

        survey_metadata = edi.survey_metadata
        actual_value = survey_metadata.get_attr_from_name(expected_field)

        if expected_field.endswith("doi"):
            assert actual_value.unicode_string() == validate_doi(value).unicode_string()
        elif isinstance(value, HttpUrl):
            assert actual_value.unicode_string() == value.unicode_string()
        else:
            assert actual_value == value

        other_field = (
            "citation_dataset.url"
            if expected_field.endswith("doi")
            else "citation_dataset.doi"
        )
        assert survey_metadata.get_attr_from_name(other_field) in [None, "None"]


def _make_tf(with_tipper=False):
    """Small TF with a declination and unit impedance."""
    tf = TF()
    tf.station = "dec01"
    tf.station_metadata.location.latitude = 31.87
    tf.station_metadata.location.longitude = -7.93
    tf.station_metadata.location.declination.value = -1.07
    tf.station_metadata.location.declination.model = "IGRF-13"
    tf.station_metadata.location.declination.epoch = "2023.5"
    tf.period = np.logspace(-2, 2, 6)
    tf.impedance = np.ones((6, 2, 2), dtype=complex)
    tf.impedance_error = np.full((6, 2, 2), 0.1)
    if with_tipper:
        tf.tipper = np.full((6, 1, 2), 0.1 + 0.0j)
        tf.tipper_error = np.full((6, 1, 2), 0.01)
    return tf


class TestRotationAngleBlocks:
    """A TROT or TROT.EXP block that differs from ZROT is reported and ZROT
    is kept."""

    EMPTY = 1.0e32

    @staticmethod
    def _write_rot(fn, zrot, blocks):
        """Write an EDI with the given ZROT values, or no ZROT block if zrot
        is None, and the given rotation blocks in place of its TROT block."""
        _make_tf(with_tipper=True).write(fn=fn, file_type="edi")
        out = []
        block = None
        for line in fn.read_text().splitlines():
            if line.startswith(">"):
                block = line[1:].split()[0].lower() if line[1:].split() else None
                if block == "zrot" and zrot is None:
                    continue
                if block == "trot":
                    for name, values in blocks.items():
                        out.append(f">{name} // {len(values)}")
                        out.append(" ".join(f"{v:.6E}" for v in values))
                    continue
            elif block == "zrot" and line.strip():
                if zrot is None:
                    continue
                line = " ".join(f"{v:.6E}" for v in zrot)
            elif block == "trot":
                continue
            out.append(line)
        fn.write_text("\n".join(out) + "\n")

    @staticmethod
    def _read_with_warnings(fn):
        messages = []
        sink = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            edi = EDI(fn=fn)
        finally:
            logger.remove(sink)
        return edi, [m for m in messages if "TROT" in m]

    def test_differing_trot_warns(self, tmp_path):
        """Test that a TROT differing from ZROT warns once and ZROT is kept."""
        fn = tmp_path / "rot_diff.edi"
        self._write_rot(fn, [5.0] * 6, {"TROT": [7.0] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, 5.0)
        assert len(warnings) == 1
        assert (
            "TROT differs from ZROT at 6 of 6 frequencies (TROT 7.0, ZROT 5.0)"
            in warnings[0]
        )
        assert "keeping ZROT" in warnings[0]

    def test_equal_trot_silent(self, tmp_path):
        """Test that a TROT equal to ZROT gives no warning."""
        fn = tmp_path / "rot_same.edi"
        self._write_rot(fn, [5.0] * 6, {"TROT": [5.0] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, 5.0)
        assert warnings == []

    def test_differing_trot_exp_warns(self, tmp_path):
        """Test that a TROT.EXP differing from ZROT warns and names TROT.EXP."""
        fn = tmp_path / "rot_exp_diff.edi"
        self._write_rot(fn, [5.0] * 6, {"TROT.EXP": [7.0] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, 5.0)
        assert len(warnings) == 1
        assert (
            "TROT.EXP differs from ZROT at 6 of 6 frequencies "
            "(TROT.EXP 7.0, ZROT 5.0)" in warnings[0]
        )

    def test_differing_angles_give_range(self, tmp_path):
        """Test that the warning gives the range of each angle where they
        differ."""
        fn = tmp_path / "rot_exp_range.edi"
        zrot = [-12.5, 0.0, 3.0, 45.25, 7.0, 7.0]
        self._write_rot(fn, zrot, {"TROT.EXP": [0.0, 0.0, 0.0, 0.0, 7.0, 7.0]})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, zrot)
        assert len(warnings) == 1
        assert (
            "TROT.EXP differs from ZROT at 3 of 6 frequencies "
            "(TROT.EXP 0.0, ZROT -12.5 to 45.25)" in warnings[0]
        )

    def test_empty_trot_exp_silent(self, tmp_path):
        """Test that a TROT.EXP holding the EMPTY value where ZROT is 0 is
        read and gives no warning."""
        fn = tmp_path / "rot_exp_empty.edi"
        self._write_rot(fn, [0.0] * 6, {"TROT.EXP": [self.EMPTY] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert "trot.exp" in edi.data_dict
        assert np.allclose(edi.rotation_angle, 0.0)
        assert warnings == []

    def test_empty_trot_exp_nonzero_zrot_silent(self, tmp_path):
        """Test that a TROT.EXP holding the EMPTY value where ZROT is not 0
        gives no warning."""
        fn = tmp_path / "rot_exp_empty_zrot.edi"
        self._write_rot(fn, [10.0] * 6, {"TROT.EXP": [self.EMPTY] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert "trot.exp" in edi.data_dict
        assert np.allclose(edi.rotation_angle, 10.0)
        assert warnings == []

    def test_empty_entries_not_compared(self, tmp_path):
        """Test that entries holding the EMPTY value in either block are left
        out of the comparison and the count."""
        fn = tmp_path / "rot_exp_part_empty.edi"
        zrot = [self.EMPTY, 5.0, 5.0, 5.0, 5.0, 5.0]
        trot = [9.0, self.EMPTY, 7.0, 7.0, 5.0, 5.0]
        self._write_rot(fn, zrot, {"TROT.EXP": trot})
        edi, warnings = self._read_with_warnings(fn)

        assert len(warnings) == 1
        assert (
            "TROT.EXP differs from ZROT at 2 of 4 frequencies "
            "(TROT.EXP 7.0, ZROT 5.0)" in warnings[0]
        )

    def test_unequal_lengths_warn_once(self, tmp_path):
        """Test that a TROT.EXP whose length differs from ZROT gives one
        warning naming both lengths and is not compared."""
        fn = tmp_path / "rot_exp_short.edi"
        self._write_rot(fn, [5.0] * 6, {"TROT.EXP": [5.0] * 3})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, 5.0)
        assert len(warnings) == 1
        assert "TROT.EXP has 3 values and ZROT has 6" in warnings[0]
        assert "differs" not in warnings[0]

    def test_no_zrot_silent(self, tmp_path):
        """Test that a TROT.EXP is not compared when there is no ZROT block."""
        fn = tmp_path / "rot_exp_no_zrot.edi"
        self._write_rot(fn, None, {"TROT.EXP": [7.0] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert "trot.exp" in edi.data_dict
        assert "zrot" not in edi.data_dict
        assert np.allclose(edi.rotation_angle, 0.0)
        assert warnings == []

    def test_both_blocks_warn_once(self, tmp_path):
        """Test that differing TROT and TROT.EXP blocks give one warning that
        names both."""
        fn = tmp_path / "rot_both.edi"
        self._write_rot(fn, [0.0] * 6, {"TROT": [9.0] * 6, "TROT.EXP": [7.0] * 6})
        edi, warnings = self._read_with_warnings(fn)

        assert np.allclose(edi.rotation_angle, 0.0)
        assert len(warnings) == 1
        assert "TROT differs from ZROT" in warnings[0]
        assert "TROT.EXP differs from ZROT" in warnings[0]

    def test_cgg_trot_exp_silent(self):
        """Test that the TROT.EXP block of the CGG example, equal to its ZROT,
        is read and gives no warning."""
        edi, warnings = self._read_with_warnings(TF_EDI_CGG)

        assert np.allclose(edi.data_dict["trot.exp"], edi.rotation_angle)
        assert warnings == []


class TestAzimuthWriteTwice:
    """Writing the same TF twice gives the same HMEAS/EMEAS AZM."""

    @staticmethod
    def _azm(fn):
        azm = {}
        for line in fn.read_text().splitlines():
            if line.startswith((">HMEAS", ">EMEAS")):
                items = dict(
                    item.split("=", 1) for item in line.split()[1:] if "=" in item
                )
                azm[items["CHTYPE"].lower()] = float(items["AZM"])
        return azm

    def test_write_twice(self, tmp_path):
        """Test that a second EDI write of the same TF gives the same AZM."""
        tf = _make_tf()
        run = tf.station_metadata.runs[0]
        for comp in ["ey", "hy"]:
            run.get_channel(comp).measurement_azimuth = 90.0

        azm = []
        for name in ["first.edi", "second.edi"]:
            tf.write(fn=tmp_path / name, file_type="edi")
            azm.append(self._azm(tmp_path / name))

        assert azm[0]["ey"] == 90.0
        assert azm[0]["hy"] == 90.0
        assert azm[1] == azm[0]


# =============================================================================
# run
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__])
