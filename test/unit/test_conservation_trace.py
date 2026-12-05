"""Unit tests for gizmo.conservation_trace on synthetic trace files (no GIZMO build)."""

import pytest

from gizmo.conservation_trace import check_conservation_traces, assert_conservation_traces

MASS_HDR = "### header\n"


def mass_line(n, tag, M, dM, L, dL):
    return f"{n:8d}  {tag:<22s}  1.0e-03  {M:.16e}  {dM:+.16e}  1.0e-08  +0.0e+00  0.0  +0.0  +0.0  {L:.16e}  {dL:+.16e}\n"


ENERGY_HDR = "# Energy step trace\n# pot_valid=1 every=1\n"


def sync_line(step, t, int_res, tot_res, scale=1.0):
    return (f"SYNC step={step} t={t:.6e} E_kin=0.5 E_th=0.5 E_mag=0 E_cr=0 E_rad=0 E_pot=-1 E_tot=0 dE_tot=0 "
            f"int_res={int_res:+.6e} tot_res={tot_res:+.6e} E_scale={scale:.6e} s_fb_sn_ia=+0 b_fb_sn=+0\n")


def stage_line(step, stage, res, bar=1e-13, eabs=1.0):
    return f"STAGE step={step} t=1e-3 stage={stage} res={res:+.6e} bar={bar:.6e} booked=+0 d_kin=+0 d_th={res:+.6e} E_abs={eabs:.6e}\n"


def write(tmp_path, mass_lines, energy_lines, energy_hdr=ENERGY_HDR):
    (tmp_path / "mass_balance_steps.txt").write_text(MASS_HDR + "".join(mass_lines))
    if energy_lines is not None:
        (tmp_path / "energy_step_trace.txt").write_text(energy_hdr + "".join(energy_lines))
    return tmp_path


CLEAN_MASS = [mass_line(0, "pre_fb_mom_p0", 1.0, 0.0, 1e-8, 0.0), mass_line(1, "post_diff_unpack", 1.0, 1e-16, 1e-8, 1e-24)]
CLEAN_ENERGY = [sync_line(1, 0.0, 0.0, 0.0), sync_line(10, 1e-3, 1e-4, 1e-4)]


def test_clean_traces_pass(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, CLEAN_ENERGY))
    assert rep.ok, rep.summary()
    assert_conservation_traces(tmp_path)


def test_stage_violation_is_a_finding(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, CLEAN_ENERGY + [stage_line(5, "fb_sn_ia", 2e-2), stage_line(9, "fb_sn_ia", 1e-2)]))
    assert not rep.ok
    f = rep.findings[0]
    assert f["kind"] == "energy_stage" and f["stage"] == "fb_sn_ia" and f["count"] == 2
    assert f["max_rel"] == pytest.approx(2e-2) and f["sum_res"] == pytest.approx(3e-2)
    with pytest.raises(AssertionError, match="fb_sn_ia"):
        assert_conservation_traces(tmp_path)


def test_integration_drift_beyond_bar_fails(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, [sync_line(1, 0.0, 0.0, 0.0), sync_line(9, 1e-3, 0.05, 0.05)]))
    assert not rep.ok and rep.findings[0]["kind"] == "energy_integration"
    assert rep.findings[0]["max_rel"] == pytest.approx(0.05)


def test_integration_not_checked_without_potential(tmp_path):
    hdr = "# Energy step trace\n# pot_valid=0 every=1\n"
    lines = [l.replace("int_res=+0.000000e+00", "int_res=nan") for l in CLEAN_ENERGY]
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, lines, hdr))
    assert rep.ok and "integration not checked" in rep.summary()


def test_mass_jump_fails(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS + [mass_line(2, "post_imf_accrete", 1.0, 1e-9, 1e-8, 0.0)], CLEAN_ENERGY))
    assert not rep.ok
    f = rep.findings[0]
    assert f["kind"] == "mass" and f["stage"] == "post_imf_accrete" and f["max_rel"] == pytest.approx(1e-9)


def test_metal_ledger_jump_fails(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS + [mass_line(2, "post_fb_thermal", 1.0, 0.0, 1e-8, 1e-15)], CLEAN_ENERGY))
    assert not rep.ok and rep.findings[0]["kind"] == "metal_ledger"


def test_missing_energy_trace_fails_when_required(tmp_path):
    write(tmp_path, CLEAN_MASS, None)
    assert not check_conservation_traces(tmp_path).ok
    assert check_conservation_traces(tmp_path, require_energy=False).ok


def test_restart_resets_integration_baseline(tmp_path):
    lines = [sync_line(1, 0.0, 0.0, 0.0), sync_line(5, 1e-3, 1e-3, 1e-3), "RESTART t=1e-3\n", sync_line(6, 1e-3, 0.0, 0.0), sync_line(9, 2e-3, 2e-3, 2e-3)]
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, lines))
    assert rep.ok, rep.summary()


def element_line(n, tag, slot, rel):
    return f"{n:8d}  {tag:<22s}  1.0e-03  {slot}  {rel:+.6e}\n"


def test_element_ledger_jump_fails(tmp_path):
    rows = [element_line(0, "baseline", "Fe", 0.0), element_line(1, "post_fb_thermal", "O", 1e-16)]
    (write(tmp_path, CLEAN_MASS, CLEAN_ENERGY) / "mass_balance_elements.txt").write_text("# elements\n" + "".join(rows))
    assert check_conservation_traces(tmp_path).ok
    (tmp_path / "mass_balance_elements.txt").write_text("# elements\n" + "".join(rows + [element_line(2, "post_fb_thermal", "Fe", 1e-6)]))
    rep = check_conservation_traces(tmp_path)
    assert not rep.ok and rep.findings[0]["kind"] == "element_ledger" and rep.findings[0]["stage"] == "post_fb_thermal:Fe"


def test_integration_note_reports_the_worst_sync(tmp_path):
    rep = check_conservation_traces(write(tmp_path, CLEAN_MASS, [sync_line(1, 0.0, 0.0, 0.0), sync_line(5, 1e-3, 3e-4, 3e-4), sync_line(10, 2e-3, 1e-4, 1e-4)]))
    assert rep.ok and any("worst |int_res|/E_scale = 3.000e-04 at t=1.000000e-03" in n for n in rep.notes)
