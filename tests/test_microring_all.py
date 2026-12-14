"""Comprehensive Automated Test Suite for MicroRing Studio v3.9.0.

Can be executed either with `pytest` (`uv run pytest`) or directly as a standalone
verification script (`python tests/test_microring_all.py`).
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from microring import (
    EO_WAFER_CUT_CATALOG,
    EOM_ELECTRODE_CATALOG,
    EOMElectrodeConfig,
    FIBER_LASER_CATALOG,
    FOUNDRY_PDK_CATALOG,
    MATERIAL_CATALOG,
    MRRDesignConfig,
    MZI_SPLITTER_CATALOG,
    MZIDesignConfig,
    PN_JUNCTION_CATALOG,
    PNDopingTCADConfig,
    PRISM_PROBLEM_CATALOG,
    RESIST_TONE_CATALOG,
    THERMAL_STRUCTURE_CATALOG,
    TUNING_MECHANISM_CATALOG,
    T_REF_K,
    ThermalSimConfig,
    WDM_SCENARIO_CATALOG,
    WDMLinkConfig,
    WaveguideCrossSectionSpec,
    agent_active_tuning,
    agent_design_mrr,
    agent_design_mzi,
    agent_eom_multiphysics,
    agent_fab_tolerance,
    agent_fit_spectrum,
    agent_high_q_fdtd,
    agent_inspect_gds,
    agent_io_coupler,
    agent_pdk_drc,
    agent_prism_optimize,
    agent_status,
    agent_sweep_mrr,
    agent_wdm_link,
    analyze_eo_wafer_orientation,
    analyze_high_q_fdtd_convergence,
    analyze_uploaded_gds,
    audit_mrr_and_pn_physics_closure,
    build_pn_heater_ring_modulator_gds,
    create_initial_session,
    design_butt_edge_coupler,
    design_eom_electrode,
    design_grating_coupler,
    detect_hardware_profile,
    export_coupler_cutout_gds,
    export_eom_electrode_gds,
    export_eom_rf_interconnect_bundle,
    export_fab_bias_array_gds,
    export_io_coupler_gds,
    export_io_coupler_interconnect,
    export_lumerical_interconnect_bundle,
    export_mrr_gds,
    export_mrr_gds_with_pdk,
    export_mzi_gds,
    export_mzi_interconnect_bundle,
    export_pdk_csv_tables,
    export_pn_doping_gds,
    export_sweep_array_gds,
    export_tcad_data_bundle,
    export_thermal_shifter_gds,
    extract_3d_electrical_lvs,
    fit_single_resonance_cmt,
    get_foundry_pdk,
    get_material_fn,
    load_pdk_from_csv_dir,
    loss_db_per_cm_to_q_int,
    process_chat_turn,
    q_int_to_loss_db_per_cm,
    run_active_tuning_analysis,
    run_compute_benchmark,
    run_fabrication_error_analysis,
    run_foundry_process_corners,
    run_gds_polygon_drc,
    run_mrr_parameter_sweep,
    run_prism_closed_loop_optimizer,
    run_waveguide_width_sweep,
    simulate_cointegrated_pn_heater_ring,
    simulate_mrr_topology,
    simulate_mzi,
    simulate_pn_doping_tcad,
    simulate_thermal_phase_shifter,
    simulate_wdm_microring_link,
    solve_gds_cutline_multiphysics,
    solve_modes_fem,
)
import microring.app_server as srv
from microring.mcp_server import handle_mcp_request
from microring.mrr_cmt_fit_predict import cmt_split_doublet_power


async def _asgi_request(
    method: str,
    path: str,
    query_string: str = "",
    json_body: dict | None = None,
) -> tuple[int, bytes]:
    """Zero-dependency in-process ASGI caller for testing `microring.app_server.app`."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"host", b"127.0.0.1:8765")]
    if json_body is not None:
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8765),
    }
    sent = False
    status_code = 500
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await srv.app(scope, receive, send)
    return status_code, b"".join(chunks)


def test_materials_and_hardware() -> None:
    assert len(MATERIAL_CATALOG) == 56
    assert {"LT_Xcut", "LT_Zcut", "BTO", "BTO_ccut", "PZT", "Au", "Ag", "ITO", "VO2_insulating", "SGSST_amorphous", "InP", "BaF2", "ZnSe"}.issubset(MATERIAL_CATALOG.keys())
    for _key, meta in MATERIAL_CATALOG.items():
        wl_m = float(meta["default_band_nm"]) * 1e-9
        props = meta["fn"](wl_m, T_REF_K)
        if meta["category"] in {"Plasmonic Metal", "ENZ / TCO"}:
            assert props.nx > 0.0 and props.kx > 0.0
        else:
            assert props.nx >= 1.0
            assert props.ny >= 1.0

    prof = detect_hardware_profile()
    bench = run_compute_benchmark(20_000)
    assert prof.to_dict()["cpu_cores"] >= 1
    assert bench["throughput_mpts_per_s"] > 0.5


def test_pure_bsd_fem_no_gpl() -> None:
    spec = WaveguideCrossSectionSpec(
        w_bottom_um=1.10,
        h_film_um=0.60,
        h_slab_um=0.0,
        sidewall_deg=82.0,
        core_material_fn=get_material_fn("4H-SiC"),
        clad_material_fn=get_material_fn("SiO2"),
        top_clad_material_fn=get_material_fn("SiO2"),
    )
    modes = solve_modes_fem(spec, 1550e-9, bend_radius_m=40e-6, num_modes=2, core_mesh_res_um=0.045)
    assert "gmsh" not in sys.modules
    assert 2.10 < float(np.real(modes[0].n_eff)) < 2.55
    assert modes[0].te_fraction > 0.85


def test_width_and_mrr_sweeps() -> None:
    w_sw = run_waveguide_width_sweep(
        core_material="Si3N4",
        h_film_um=0.40,
        w_min_um=0.70,
        w_max_um=1.80,
        num_points=4,
    )
    assert len(w_sw["widths_um"]) == 4
    assert 0.70 <= w_sw["single_mode_max_width_um"] <= 1.80

    base = MRRDesignConfig(
        topology="pulley_ap",
        core_material="4H-SiC",
        film_height_um=0.60,
        ring_width_um=1.10,
        bus_width_um=0.82,
        ring_radius_um=40.0,
        gap_thru_um=0.25,
    )
    init = simulate_mrr_topology(base)
    theta_cc = float(init["critical_coupling"]["recommended_value"])
    cc_res = simulate_mrr_topology(replace(base, pulley_angle_thru_deg=theta_cc))
    assert cc_res["metrics"]["ER_thru_dB"] > 35.0

    m_sw = run_mrr_parameter_sweep(base, "gap_thru_um", [0.20, 0.25, 0.30])
    assert len(m_sw["ER_thru_dB"]) == 3


def test_bidirectional_gds_roundtrip() -> None:
    cases = [
        ("point_circular_ap", {}),
        ("racetrack_ad", {"straight_length_um": 14.0}),
        ("pulley_ap", {"pulley_angle_thru_deg": 24.0}),
        ("vernier_crow_ad", {"ring2_radius_um": 43.0, "inter_ring_gap_um": 0.35}),
    ]
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        for topology, extra in cases:
            cfg = MRRDesignConfig(
                topology=topology,
                core_material="Si3N4",
                ring_radius_um=40.0,
                ring_width_um=1.20,
                bus_width_um=0.95,
                gap_thru_um=0.25,
                gap_drop_um=0.28,
                **extra,
            )
            gds_file = tmp_path / f"sample_{topology}.gds"
            export_mrr_gds(cfg, gds_file)
            info = analyze_uploaded_gds(gds_file)
            ext = info["extracted_geometry"]

            assert ext["topology"] == topology, f"Expected {topology}, got {ext['topology']}"
            assert abs(ext["ring_radius_um"] - 40.0) < 0.08
            assert abs(ext["ring_width_um"] - 1.20) < 0.04
            assert abs(ext["gap_thru_um"] - 0.25) < 0.02
            if topology == "racetrack_ad":
                assert abs(ext["straight_length_um"] - 14.0) < 0.15

        arr_file = tmp_path / "sweep_arr.gds"
        export_sweep_array_gds(cfg, "gap_thru_um", [0.20, 0.25, 0.30], arr_file)
        assert arr_file.is_file()
        assert arr_file.with_suffix(".lyp").is_file()


def test_conversational_copilot_flow() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. Guided step-by-step wizard (1 question at a time + dB/cm propagation loss)
        s0 = create_initial_session(lang="en")
        g1 = process_chat_turn(s0, "Start step-by-step microring design", gds_export_dir=tmp_path)
        assert g1["wizard_step"] == 2
        g2 = process_chat_turn(g1["session"], "Wavelength = 1550 nm", gds_export_dir=tmp_path)
        assert g2["wizard_step"] == 3
        g3 = process_chat_turn(g2["session"], "Core material: Si3N4", gds_export_dir=tmp_path)
        assert g3["wizard_step"] == 4
        g4 = process_chat_turn(g3["session"], "Confirm stack and solve 2D modes", gds_export_dir=tmp_path)
        assert "width_sweep_result" in g4 and g4["wizard_step"] == 5
        g5 = process_chat_turn(g4["session"], "Propagation loss = 0.85 dB/cm", gds_export_dir=tmp_path)
        assert g5["wizard_step"] == 5 and abs(g5["session"]["config"]["alpha_loss_db_per_cm"] - 0.85) < 1e-4

        # Live EN -> ZH language switch mid-step without losing design state
        g_lang = process_chat_turn(g5["session"], "__switch_lang__", gds_export_dir=tmp_path, lang="zh")
        assert g_lang["session"]["lang"] == "zh"
        assert abs(g_lang["session"]["config"]["alpha_loss_db_per_cm"] - 0.85) < 1e-4

        g6 = process_chat_turn(g_lang["session"], "FSR 200 GHz, 点耦合两端口", gds_export_dir=tmp_path, lang="zh")
        assert "mrr_result" in g6 and g6["wizard_step"] == 6
        assert abs(g6["mrr_result"]["metrics"]["alpha_loss_db_per_cm"] - 0.85) < 1e-3
        fsr_hit = g6["mrr_result"]["metrics"]["FSR_GHz"]
        assert 180.0 <= fsr_hit <= 220.0

        r3 = process_chat_turn(g6["session"], "Apply critical coupling", gds_export_dir=tmp_path, lang="en")
        assert r3["mrr_result"]["metrics"]["ER_thru_dB"] > 30.0

        r_sw_loss = process_chat_turn(r3["session"], "Sweep propagation loss", gds_export_dir=tmp_path, lang="en")
        assert "mrr_sweep_result" in r_sw_loss
        assert r_sw_loss["mrr_sweep_result"]["param_name"] == "alpha_loss_db_per_cm"

        r4 = process_chat_turn(r3["session"], "Export single GDS layout", gds_export_dir=tmp_path)
        assert "gds_export" in r4
        assert Path(r4["gds_export"]["gds_path"]).is_file()

        # 2. Fast-forward Chinese one-shot prompt
        r_zh = process_chat_turn(
            create_initial_session(lang="zh"),
            "220 nm SOI 跑道微环 四端口 损耗 1.8 dB/cm FSR 150 GHz 开始仿真",
            gds_export_dir=tmp_path,
            lang="zh",
        )
        assert r_zh["session"]["config"]["core_material"] == "Si"
        assert r_zh["session"]["config"]["topology"] == "racetrack_ad"
        assert abs(r_zh["mrr_result"]["metrics"]["alpha_loss_db_per_cm"] - 1.8) < 1e-3


def test_cmt_spectrum_fitter() -> None:
    # Exact bidirectional loss [dB/cm] <-> Q_int identity check
    q_calc = loss_db_per_cm_to_q_int(0.75, ng=2.12, wavelength_nm=1550.0)
    alpha_back = q_int_to_loss_db_per_cm(q_calc, ng=2.12, wavelength_nm=1550.0)
    assert abs(alpha_back - 0.75) < 1e-6

    wl = np.linspace(1550.47, 1550.53, 300)
    tr = cmt_split_doublet_power(
        wl, 1550.500, kappa_int_ghz=0.18, kappa_ext_ghz=0.14, mu_split_ghz=0.26
    )
    summary, _, _ = fit_single_resonance_cmt(
        wl, tr, model_type="auto", known_regime="undercoupled", ng_assumed=2.10, ring_length_um=250.0
    )
    assert summary.model_type == "split_doublet"
    assert summary.r_squared > 0.999
    assert summary.alpha_loss_db_per_cm > 0.05

    # Also test logarithmic dB/dBm trace auto-conversion
    tr_dbm = -8.5 + 10.0 * np.log10(np.clip(tr, 1e-5, None))
    summary_db, _, _ = fit_single_resonance_cmt(
        wl, tr_dbm, model_type="split_doublet", known_regime="undercoupled", ng_assumed=2.10
    )
    assert abs(summary_db.alpha_loss_db_per_cm - summary.alpha_loss_db_per_cm) < 0.03


def test_http_endpoints_and_gds_upload() -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            old_exp, old_up = srv.GDS_EXPORT_DIR, srv.GDS_UPLOAD_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "exports"
            srv.GDS_UPLOAD_DIR = tmp_path / "uploads"
            try:
                st, body = await _asgi_request("GET", "/")
                assert st == 200 and b"MicroRing Studio" in body and b"setLanguage('zh')" in body

                st, body = await _asgi_request("GET", "/api/materials")
                assert st == 200 and len(json.loads(body)["materials"]) == 56

                st, body_zh = await _asgi_request("POST", "/api/chat_init", query_string="lang=zh")
                assert st == 200 and json.loads(body_zh)["session"]["lang"] == "zh"

                st, body = await _asgi_request("POST", "/api/chat_init")
                init = json.loads(body)

                st, body = await _asgi_request("GET", "/api/ai_backends")
                assert st == 200
                ai_bk = json.loads(body)
                assert ai_bk["offline"] is True and "claude_cli_available" in ai_bk and "codex_cli_available" in ai_bk

                st, body = await _asgi_request(
                    "POST",
                    "/api/chat",
                    json_body={
                        "session": init["session"],
                        "message": "220 nm SOI strip, TE0 at 1550 nm, R = 15 um, simulate",
                        "ai_mode": "offline",
                    },
                )
                assert st == 200
                chat = json.loads(body)
                assert "mrr_result" in chat and chat.get("ai_mode") == "offline"

                st, body = await _asgi_request("POST", "/api/export_gds", json_body=chat["session"]["config"])
                assert st == 200
                exp = json.loads(body)

                q_str = exp["gds_download_url"].split("?", 1)[1]
                st, gds_bytes = await _asgi_request("GET", "/api/download_file", query_string=q_str)
                assert st == 200 and len(gds_bytes) > 100

                b64_gds = base64.b64encode(gds_bytes).decode("ascii")
                st, body = await _asgi_request(
                    "POST",
                    "/api/upload_gds",
                    json_body={"filename": "roundtrip_test.gds", "content_b64": b64_gds, "session": chat["session"]},
                )
                assert st == 200
                up = json.loads(body)
                assert abs(up["gds_info"]["extracted_geometry"]["ring_radius_um"] - 15.0) < 0.08
            finally:
                srv.GDS_EXPORT_DIR, srv.GDS_UPLOAD_DIR = old_exp, old_up

    asyncio.run(_run())


def test_agent_tools_and_mcp_minimal_tokens() -> None:
    # 1. MCP handshake + tools/list
    init_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "microring-studio"
    list_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None and len(list_resp["result"]["tools"]) == 70

    # 2. Compact MCP design + critical coupling + GDS export (< 550 chars => < ~140 tokens!)
    call_resp = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "microring_design_mrr",
            "arguments": {
                "top": "pulley_ap",
                "mat": "4H-SiC",
                "h_um": 0.60,
                "w_ring_um": 1.10,
                "w_bus_um": 0.82,
                "r_um": 40.0,
                "gap_um": 0.25,
                "apply_cc": True,
                "export_gds": True,
            },
        },
    })
    assert call_resp is not None and not call_resp["result"]["isError"]
    compact_text = call_resp["result"]["content"][0]["text"]
    assert len(compact_text) < 600, f"Agent response too verbose ({len(compact_text)} chars): {compact_text}"
    parsed = json.loads(compact_text)
    assert parsed["ER_dB"] > 35.0
    assert Path(parsed["gds"]).is_file()

    # 3. Inspect exported GDS & run cached sweep (< 600 chars each)
    gds_kpi = agent_inspect_gds({"gds_path": parsed["gds"]})
    assert gds_kpi["extracted"]["topology"] == "pulley_ap"
    sw_kpi = agent_sweep_mrr({
        "top": "pulley_ap",
        "mat": "4H-SiC",
        "h_um": 0.60,
        "w_ring_um": 1.10,
        "w_bus_um": 0.82,
        "r_um": 40.0,
        "gap_um": 0.25,
        "param_name": "gap_thru_um",
        "v_min": 0.20,
        "v_max": 0.30,
        "num_points": 5,
    })
    assert len(json.dumps(sw_kpi, separators=(",", ":"))) < 450


def test_multiband_vis_1310_midir_and_warnings() -> None:
    # 1. Visible 532 nm Si3N4
    vis = simulate_mrr_topology(
        MRRDesignConfig(
            topology="point_circular_ap",
            core_material="Si3N4",
            clad_material="SiO2",
            top_clad_material="SiO2",
            film_height_um=0.18,
            ring_width_um=0.38,
            bus_width_um=0.34,
            ring_radius_um=25.0,
            gap_thru_um=0.14,
            wavelength_nm=532.0,
            span_nm=2.2,
        )
    )
    assert 1.65 < vis["metrics"]["neff_ring"] < 2.08
    assert len(vis["wavelength_warnings"]) == 0

    # 2. Datacom O-band 1310 nm SOI
    oband = simulate_mrr_topology(
        MRRDesignConfig(
            topology="point_circular_ad",
            core_material="Si",
            clad_material="SiO2",
            top_clad_material="SiO2",
            film_height_um=0.22,
            ring_width_um=0.40,
            bus_width_um=0.38,
            ring_radius_um=15.0,
            gap_thru_um=0.16,
            gap_drop_um=0.20,
            wavelength_nm=1310.0,
            span_nm=10.0,
        )
    )
    assert 2.45 < oband["metrics"]["neff_ring"] < 2.95
    assert oband["metrics"]["ng_ring"] > 3.80
    assert len(oband["wavelength_warnings"]) == 0

    # 3. Mid-IR 4200 nm Ge on CaF2
    mir = simulate_mrr_topology(
        MRRDesignConfig(
            topology="point_circular_ap",
            core_material="Ge",
            clad_material="CaF2",
            top_clad_material="Air",
            film_height_um=1.40,
            slab_height_um=0.30,
            ring_width_um=2.00,
            bus_width_um=1.80,
            ring_radius_um=65.0,
            gap_thru_um=0.40,
            wavelength_nm=4200.0,
            span_nm=35.0,
        )
    )
    assert 3.40 < mir["metrics"]["neff_ring"] < 4.05
    assert len(mir["wavelength_warnings"]) == 0

    # 4. Physical opacity warnings: c-Si at 532 nm & SiO2 cladding at 4500 nm
    bad_vis = simulate_mrr_topology(
        MRRDesignConfig(core_material="Si", wavelength_nm=532.0, film_height_um=0.18, ring_width_um=0.35, bus_width_um=0.30)
    )
    assert len(bad_vis["wavelength_warnings"]) >= 1
    assert bad_vis["metrics"]["Q_int"] < 5000


def test_fabrication_dose_and_pr_tolerance() -> None:
    assert {"positive_pr", "negative_pr", "direct_cd"}.issubset(RESIST_TONE_CATALOG.keys())
    cfg = MRRDesignConfig(
        topology="point_circular_ap",
        core_material="Si",
        film_height_um=0.22,
        ring_width_um=0.48,
        bus_width_um=0.45,
        ring_radius_um=15.0,
        gap_thru_um=0.18,
        wavelength_nm=1550.0,
    )

    # 1. Positive PR: over-dose (+15%, last corner) shrinks W, widens gap, blue-shifts lambda_0
    pos = run_fabrication_error_analysis(cfg, resist_tone="positive_pr", max_dose_error_pct=15.0, num_points=5)
    pos_over = pos["corners"][-1]
    assert pos_over["dose_error_pct"] > 0 and pos_over["delta_cd_nm"] < -15.0
    assert pos_over["gap_fab_um"] > 0.18
    assert pos_over["delta_wl_res_nm"] < -0.5

    # 2. Negative PR: over-dose (+15%, last corner) blooms W, shrinks gap, red-shifts lambda_0
    neg = run_fabrication_error_analysis(cfg, resist_tone="negative_pr", max_dose_error_pct=15.0, num_points=5)
    neg_over = neg["corners"][-1]
    assert neg_over["dose_error_pct"] > 0 and neg_over["delta_cd_nm"] > 15.0
    assert neg_over["gap_fab_um"] < 0.18
    assert neg_over["delta_wl_res_nm"] > 0.5
    assert len(neg["corner_spectra"]["nominal"]["detuning_pm"]) > 100

    # 3. 5-cell pre-biased GDS + Copilot + HTTP + MCP integration
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        gds_meta = export_fab_bias_array_gds(cfg, tmp_path / "opc_bias_test.gds")
        assert Path(gds_meta["gds_path"]).is_file()
        assert Path(gds_meta["lyp_path"]).is_file()
        assert gds_meta["num_cells"] == 5 and len(gds_meta["cells"]) == 5

        s0 = create_initial_session(lang="en")
        c_fab = process_chat_turn(
            s0,
            "check over dose or under dose nagetive PR +/- 15%",
            gds_export_dir=tmp_path,
        )
        assert c_fab["ui_view"] == "fab"
        assert c_fab["fab_result"]["resist_tone"] == "negative_pr"

        c_opc = process_chat_turn(
            c_fab["session"],
            "Export 5-cell pre-biased GDS",
            gds_export_dir=tmp_path,
        )
        assert "gds_export" in c_opc and Path(c_opc["gds_export"]["gds_path"]).is_file()

        async def _check_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_exp"
            try:
                st, b_fab = await _asgi_request(
                    "POST",
                    "/api/fab_tolerance",
                    json_body={"config": asdict(cfg), "resist_tone": "positive_pr", "max_dose_error_pct": 12.0, "num_points": 5},
                )
                assert st == 200 and json.loads(b_fab)["resist_tone"] == "positive_pr"
                st2, b_gds = await _asgi_request(
                    "POST",
                    "/api/export_fab_gds",
                    json_body={"config": asdict(cfg)},
                )
                assert st2 == 200 and "gds_download_url" in json.loads(b_gds)
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_http())

    mcp_fab = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {
            "name": "microring_fab_tolerance",
            "arguments": {
                "mat": "Si",
                "h_um": 0.22,
                "w_ring_um": 0.48,
                "w_bus_um": 0.45,
                "r_um": 15.0,
                "gap_um": 0.18,
                "resist": "positive_pr",
                "dose_pct": 15.0,
                "num_points": 5,
                "export_bias_gds": True,
            },
        },
    })
    assert mcp_fab is not None and not mcp_fab["result"]["isError"]
    mcp_txt = mcp_fab["result"]["content"][0]["text"]
    assert len(mcp_txt) < 620
    mcp_json = json.loads(mcp_txt)
    assert Path(mcp_json["csv"]).is_file() and Path(mcp_json["bias_gds"]).is_file()


def test_active_tuning_2d_fem_and_interconnect() -> None:
    assert {"thermo_optic", "pockels_eo", "si_pn_depletion", "si_pin_injection"}.issubset(
        TUNING_MECHANISM_CATALOG.keys()
    )

    # 1. Silicon Lateral PN Depletion (reverse bias widens W_dep -> red-shifts resonance & lowers modal FCA)
    soi_cfg = MRRDesignConfig(
        topology="point_circular_ap",
        core_material="Si",
        film_height_um=0.22,
        slab_height_um=0.09,
        ring_width_um=0.48,
        bus_width_um=0.44,
        ring_radius_um=20.0,
        gap_thru_um=0.16,
        wavelength_nm=1550.0,
        span_nm=6.0,
    )
    pn = run_active_tuning_analysis(
        soi_cfg, mechanism="si_pn_depletion", drive_type="voltage_v", bias_values=[0.0, -2.0, -5.0]
    )
    assert pn["states"][-1]["resonance_shift_pm"] > 30.0
    assert pn["states"][-1]["alpha_active_only_db_per_cm"] < pn["states"][0]["alpha_active_only_db_per_cm"]
    assert 0.5 < pn["efficiency"]["V_pi_L_v_cm"] < 6.0
    assert pn["geometry_physics"]["f_3db_eo_ghz"] > 5.0

    # 2. Silicon PIN Forward Injection (carrier plasma blue-shift + rising modal FCA)
    pin = run_active_tuning_analysis(
        soi_cfg, mechanism="si_pin_injection", drive_type="current_ma", bias_values=[0.0, 0.5, 1.5]
    )
    assert pin["states"][-1]["resonance_shift_pm"] < -40.0
    assert pin["states"][-1]["alpha_active_only_db_per_cm"] > pin["states"][0]["alpha_active_only_db_per_cm"] + 1.0

    # 3. Anisotropic Pockels EO (2D Laplace electrode gap sensitivity + direct E-field input)
    tfln_cfg = MRRDesignConfig(
        topology="racetrack_ap",
        core_material="LN_Xcut",
        film_height_um=0.60,
        slab_height_um=0.30,
        ring_width_um=1.20,
        bus_width_um=1.00,
        ring_radius_um=60.0,
        straight_length_um=60.0,
        gap_thru_um=0.30,
        wavelength_nm=1550.0,
    )
    eo_narrow = run_active_tuning_analysis(
        tfln_cfg, mechanism="pockels_eo", drive_type="voltage_v", bias_values=[-10.0, 0.0, 10.0], electrode_gap_um=3.2
    )
    eo_wide = run_active_tuning_analysis(
        tfln_cfg, mechanism="pockels_eo", drive_type="voltage_v", bias_values=[-10.0, 0.0, 10.0], electrode_gap_um=5.6
    )
    assert eo_narrow["efficiency"]["V_pi_L_v_cm"] < eo_wide["efficiency"]["V_pi_L_v_cm"]
    eo_efield = run_active_tuning_analysis(
        tfln_cfg, mechanism="pockels_eo", drive_type="e_field_v_per_um", bias_values=[-8.0, 0.0, 8.0]
    )
    assert abs(eo_efield["efficiency"]["wavelength_slope"]) > 30.0

    # 4. Thermo-Optic Microheater (2D Fourier FEM BOX thickness sensitivity + direct temperature input)
    sin_cfg = MRRDesignConfig(
        topology="point_circular_ap",
        core_material="Si3N4",
        film_height_um=0.40,
        ring_width_um=1.20,
        bus_width_um=1.00,
        ring_radius_um=40.0,
        gap_thru_um=0.25,
        wavelength_nm=1550.0,
    )
    to_thin = run_active_tuning_analysis(
        sin_cfg, mechanism="thermo_optic", drive_type="current_ma", bias_values=[0.0, 4.0, 8.0], box_thickness_um=1.8
    )
    to_thick = run_active_tuning_analysis(
        sin_cfg, mechanism="thermo_optic", drive_type="current_ma", bias_values=[0.0, 4.0, 8.0], box_thickness_um=3.6
    )
    assert to_thick["geometry_physics"]["r_th_core_k_per_mw"] > to_thin["geometry_physics"]["r_th_core_k_per_mw"]
    assert to_thick["efficiency"]["P_pi_mw"] < to_thin["efficiency"]["P_pi_mw"]

    to_dt = run_active_tuning_analysis(
        sin_cfg, mechanism="thermo_optic", drive_type="delta_temp_k", bias_values=[0.0, 20.0, 50.0]
    )
    assert to_dt["efficiency"]["wavelength_slope"] > 8.0

    # 5. Lumerical INTERCONNECT export + Copilot + ASGI HTTP + MCP (<150 tokens)
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        ic = export_lumerical_interconnect_bundle(soi_cfg, pn, tmp_path / "ic_soi_pn", make_zip=True)
        assert ic["passivity_verified"] is True
        assert Path(ic["spar_dat"]).is_file() and Path(ic["active_neff_table"]).is_file()
        assert Path(ic["lsf_script"]).is_file() and Path(ic["zip_path"]).is_file()

        # Verify strictly ascending frequency in SPAR .dat and non-negative Im(neff) in OMM .txt
        spar_lines = [
            ln.split() for ln in Path(ic["spar_dat"]).read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith("(")
        ]
        freqs = [float(r[0]) for r in spar_lines[:20]]
        assert all(freqs[i] < freqs[i + 1] for i in range(len(freqs) - 1))

        omm_lines = [
            [float(x) for x in ln.split()]
            for ln in Path(ic["active_neff_table"]).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert all(omm_lines[i][0] < omm_lines[i + 1][0] for i in range(len(omm_lines) - 1))
        assert all(row[2] >= 0.0 for row in omm_lines)

        c_tune = process_chat_turn(
            create_initial_session(lang="en"),
            "Si PN junction tuning spectra at 0, -2, -5 V and export Lumerical INTERCONNECT",
            gds_export_dir=tmp_path,
        )
        assert c_tune["ui_view"] == "tuning"
        assert "tuning_result" in c_tune and "interconnect_export" in c_tune

        async def _check_tune_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_ic"
            try:
                st1, b1 = await _asgi_request(
                    "POST",
                    "/api/active_tuning",
                    json_body={"config": asdict(sin_cfg), "drive_type": "delta_temp_k", "bias_values": [0, 25, 50]},
                )
                assert st1 == 200 and json.loads(b1)["efficiency"]["mechanism"] == "thermo_optic"
                st2, b2 = await _asgi_request(
                    "POST",
                    "/api/export_interconnect",
                    json_body={"config": asdict(soi_cfg), "mechanism": "si_pn_depletion", "bias_values": [0, -2, -4]},
                )
                d2 = json.loads(b2)
                assert st2 == 200 and "zip_download_url" in d2
                q_dl = d2["zip_download_url"].split("?", 1)[1]
                st3, zbytes = await _asgi_request("GET", "/api/download_file", query_string=q_dl)
                assert st3 == 200 and len(zbytes) > 500
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_tune_http())

    mcp_tune = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 108,
        "method": "tools/call",
        "params": {
            "name": "microring_active_tuning",
            "arguments": {
                "mat": "Si",
                "h_um": 0.22,
                "slab_um": 0.09,
                "w_ring_um": 0.48,
                "w_bus_um": 0.44,
                "r_um": 20.0,
                "gap_um": 0.20,
                "mechanism": "si_pn_depletion",
                "biases": [0.0, -2.0, -5.0],
                "export_interconnect": True,
            },
        },
    })
    assert mcp_tune is not None and not mcp_tune["result"]["isError"]
    t_txt = mcp_tune["result"]["content"][0]["text"]
    assert len(t_txt) < 620, f"MCP active_tuning too verbose ({len(t_txt)} chars): {t_txt}"
    t_json = json.loads(t_txt)
    assert Path(t_json["csv"]).is_file() and Path(t_json["interconnect_zip"]).is_file()


def test_io_couplers_and_high_q_fdtd_convergence() -> None:
    assert {"SMF28_1550", "Lensed_2p5um", "DFB_Laser_Butt", "MidIR_InF3"}.issubset(
        FIBER_LASER_CATALOG.keys()
    )

    # 1. Butt / Edge Coupler (2D Vector Maxwell FEM + Poynting Overlap + Adiabatic EME)
    butt_soi = design_butt_edge_coupler(
        core_material="Si",
        wavelength_nm=1550.0,
        film_height_um=0.22,
        w_bus_um=0.45,
        taper_length_um=180.0,
        fiber_preset="Lensed_2p5um",
    )
    assert 0.12 <= butt_soi["w_tip_um"] <= 0.28
    assert butt_soi["metrics"]["total_il_db"] < 1.5
    assert butt_soi["metrics"]["tol_1db_x_um"] > 0.25
    assert butt_soi["metrics"]["return_loss_db"] > 25.0

    butt_dfb = design_butt_edge_coupler(
        core_material="Si3N4",
        wavelength_nm=1310.0,
        film_height_um=0.30,
        w_bus_um=0.90,
        taper_length_um=160.0,
        fiber_preset="DFB_Laser_Butt",
    )
    assert butt_dfb["metrics"]["total_il_db"] < 1.5
    assert butt_dfb["metrics"]["tol_1db_y_um"] > 0.18

    # 2. Surface Grating Coupler (Bragg/Apodized Synthesis + Native 2D Full-Wave Maxwell FDFD)
    gc_unif = design_grating_coupler(
        core_material="Si",
        wavelength_nm=1550.0,
        film_height_um=0.22,
        etch_depth_um=0.07,
        fiber_angle_deg=10.0,
        apodized=False,
        focusing=True,
        box_thickness_um=2.0,
        fiber_preset="SMF28_1550",
    )
    gc_apod = design_grating_coupler(
        core_material="Si",
        wavelength_nm=1550.0,
        film_height_um=0.22,
        etch_depth_um=0.07,
        fiber_angle_deg=10.0,
        apodized=True,
        focusing=True,
        box_thickness_um=2.0,
        fiber_preset="SMF28_1550",
    )
    assert 1.5 < gc_unif["metrics"]["peak_il_db"] < 4.5
    assert 1.5 < gc_apod["metrics"]["peak_il_db"] < gc_unif["metrics"]["peak_il_db"] + 0.1
    assert gc_apod["metrics"]["bw_1db_nm"] > 20.0
    assert gc_apod["metrics"]["s11_db"] < -15.0
    assert gc_apod["field_2d"] is not None and len(gc_apod["field_2d"]["E_norm"]) > 20

    # 3. High-Q & Ultra-High-Q (Q > 1.5e7) Convergence + Coupler Cutout + GDS/INTERCONNECT/Copilot/HTTP/MCP
    hq_seed = MRRDesignConfig(
        topology="pulley_ap",
        core_material="Si3N4",
        film_height_um=0.40,
        ring_width_um=1.30,
        bus_width_um=0.95,
        ring_radius_um=80.0,
        gap_thru_um=0.35,
        pulley_angle_thru_deg=14.0,
        wavelength_nm=1550.0,
        alpha_loss_db_per_cm=0.06,
    )
    hq_scout = simulate_mrr_topology(hq_seed)
    cc_param = hq_scout["critical_coupling"]["parameter"]
    cc_val = float(hq_scout["critical_coupling"]["recommended_value"])
    hq_cfg = replace(hq_seed, **{cc_param: cc_val})

    hq = analyze_high_q_fdtd_convergence(hq_cfg, sim_times_ps=[25.0, 200.0, 1000.0])
    assert hq["Q_loaded"] > 2.0e6
    assert hq["required_fdtd_sim_time_1e5_ns"] > 15.0
    assert hq["true_converged_er_db"] > 25.0
    assert hq["truncated_fdtd_traces"][0]["apparent_er_db"] < hq["true_converged_er_db"] - 10.0
    assert hq["time_domain_speedup_factor"] > 10000

    # Extreme Ultra-High-Q (alpha = 0.01 dB/cm -> Q_int ~ 3.6e7, Q_loaded ~ 1.8e7 at critical coupling)
    uhq_seed = replace(hq_seed, topology="point_circular_ap", alpha_loss_db_per_cm=0.01, gap_thru_um=0.65, span_nm=2.0)
    uhq_cc_gap = float(simulate_mrr_topology(uhq_seed)["critical_coupling"]["recommended_value"])
    uhq_spec = simulate_mrr_topology(replace(uhq_seed, gap_thru_um=uhq_cc_gap))
    assert uhq_spec["metrics"]["Q_loaded"] > 1.5e7
    assert uhq_spec["metrics"]["FWHM_pm"] < 0.15

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        gds_loop = export_io_coupler_gds(
            gc_apod, tmp_path / "gc_loopback.gds", include_ring_loopback=True, ring_config=hq_cfg
        )
        assert Path(gds_loop["gds_path"]).is_file() and Path(gds_loop["lyp_path"]).is_file()
        assert len(gds_loop["cells"]) >= 3

        ic_gc = export_io_coupler_interconnect(gc_apod, tmp_path / "ic_gc")
        assert ic_gc["passivity_verified"] is True
        assert Path(ic_gc["spar_path"]).is_file() and Path(ic_gc["zip_path"]).is_file()

        cut = export_coupler_cutout_gds(hq_cfg, tmp_path / "cutout.gds")
        assert Path(cut["gds_path"]).is_file() and Path(cut["lsf_path"]).is_file()

        # Copilot EN + ZH turns
        c_gc = process_chat_turn(
            create_initial_session(lang="en"),
            "Design apodized focusing grating coupler on 220 nm Si and export 127um loopback GDS",
            gds_export_dir=tmp_path,
        )
        assert c_gc["ui_view"] == "io" and c_gc["io_result"]["coupler_type"] == "grating_coupler"
        assert "gds_export" in c_gc

        c_hq_zh = process_chat_turn(
            create_initial_session(lang="zh"),
            "为什么高Q氮化硅微环在 Lumerical FDTD 中很慢无法收敛？导出耦合区切片 GDS",
            gds_export_dir=tmp_path,
        )
        assert c_hq_zh["ui_view"] == "io" and "high_q_result" in c_hq_zh and "gds_export" in c_hq_zh

        # ASGI HTTP endpoints
        async def _check_io_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_io"
            try:
                st1, b1 = await _asgi_request(
                    "POST",
                    "/api/io_coupler",
                    json_body={"coupler_type": "butt_edge", "core_material": "Si", "film_height_um": 0.22, "fiber_preset": "Lensed_2p5um"},
                )
                d1 = json.loads(b1)
                assert st1 == 200 and d1["coupler_type"] == "butt_edge"

                st2, b2 = await _asgi_request(
                    "POST",
                    "/api/export_io_gds",
                    json_body={"coupler_result": d1, "include_ring_loopback": True},
                )
                assert st2 == 200 and "gds_download_url" in json.loads(b2)

                st3, b3 = await _asgi_request(
                    "POST",
                    "/api/export_io_interconnect",
                    json_body={"coupler_result": d1},
                )
                assert st3 == 200 and json.loads(b3)["passivity_verified"] is True

                st4, b4 = await _asgi_request(
                    "POST",
                    "/api/high_q_fdtd",
                    json_body={"config": asdict(hq_cfg), "export_cutout": True},
                )
                d4 = json.loads(b4)
                assert st4 == 200 and "cutout" in d4 and "lsf_download_url" in d4["cutout"]
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_io_http())

    # Agent CLI helpers & MCP (<150 tokens)
    a_io = agent_io_coupler({"coupler_type": "butt_edge", "mat": "Si", "h_um": 0.22, "export_gds": True})
    assert a_io["IL_total_dB"] < 1.5 and Path(a_io["gds"]).is_file()
    a_hq = agent_high_q_fdtd({"mat": "Si3N4", "r_um": 80.0, "loss_db_cm": 0.08, "apply_cc": True, "export_cutout_gds": True})
    assert a_hq["Q_L"] > 1.5e6 and Path(a_hq["cutout_gds"]).is_file()

    mcp_io = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 112,
        "method": "tools/call",
        "params": {
            "name": "microring_io_coupler",
            "arguments": {"coupler_type": "grating_coupler", "mat": "Si", "h_um": 0.22, "etch_um": 0.07, "export_interconnect": True},
        },
    })
    assert mcp_io is not None and not mcp_io["result"]["isError"]
    io_txt = mcp_io["result"]["content"][0]["text"]
    assert len(io_txt) < 620, f"MCP io_coupler too verbose ({len(io_txt)} chars): {io_txt}"

    mcp_hq = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 113,
        "method": "tools/call",
        "params": {
            "name": "microring_high_q_fdtd",
            "arguments": {"mat": "Si3N4", "r_um": 90.0, "loss_db_cm": 0.08, "gap_um": 0.38, "export_cutout_gds": True},
        },
    })
    assert mcp_hq is not None and not mcp_hq["result"]["isError"]
    hq_txt = mcp_hq["result"]["content"][0]["text"]
    assert len(hq_txt) < 620, f"MCP high_q_fdtd too verbose ({len(hq_txt)} chars): {hq_txt}"


def test_mzi_splitters_tuning_gds_and_interconnect() -> None:
    assert {"directional_coupler", "mmi_2x2", "mmi_1x2", "y_branch"}.issubset(MZI_SPLITTER_CATALOG.keys())

    # 1. All 4 MZI 50:50 splitters without 3D FDTD (2D-FEM Supermode + Multi-Mode EME + Apex Overlap)
    for sp_key in ("directional_coupler", "mmi_2x2", "mmi_1x2", "y_branch"):
        res_sp = simulate_mzi(
            MZIDesignConfig(
                core_material="Si",
                film_height_um=0.22,
                slab_height_um=0.0,
                arm1_width_um=0.45,
                arm1_length_um=300.0,
                delta_length_um=80.0,
                splitter_type=sp_key,
                span_nm=24.0,
                num_spectrum_points=1001,
            ),
            include_active_tuning=False,
        )
        ss = res_sp["splitter"]["summary"]
        mm = res_sp["metrics"]
        assert ss["excess_loss_db"] < 1.35, f"{sp_key} excess loss too high: {ss['excess_loss_db']} dB"
        assert 35.0 <= ss["split_bar_pct_at_wl0"] <= 52.0
        assert 5.5 <= mm["FSR_nm"] <= 9.0
        assert mm["ER_bar_passive_dB"] > 22.0
        # Strict passivity check across entire spectrum
        bar_t = np.asarray(res_sp["passive_spectrum"]["bar_T"], dtype=float)
        cross_t = (
            np.asarray(res_sp["passive_spectrum"]["cross_T"], dtype=float)
            if res_sp["has_cross_port"]
            else np.zeros_like(bar_t)
        )
        assert float(np.max(bar_t + cross_t)) <= 1.0001
        if sp_key in ("mmi_2x2", "mmi_1x2"):
            fmap = res_sp["splitter"]["field_map"]
            assert fmap is not None and len(fmap["E_norm"]) > 20 and ss["guided_modes_solved"] >= 4

    # 2. Active MZI Modulators: Si PN Push-Pull, X-Cut TFLN EO Push-Pull, & Si3N4 Thermo-Optic + RAMZI
    pn_mzi = simulate_mzi(
        MZIDesignConfig(
            core_material="Si",
            film_height_um=0.22,
            slab_height_um=0.09,
            arm1_width_um=0.48,
            arm1_length_um=1500.0,
            delta_length_um=60.0,
            splitter_type="mmi_2x2",
            span_nm=18.0,
        ),
        include_active_tuning=True,
        mechanism="si_pn_depletion",
        drive_scheme="push_pull",
        bias_values=[0.0, -2.0, -4.0],
    )
    act_pn = pn_mzi["active_tuning"]
    assert act_pn is not None
    assert 0.45 < act_pn["v_pi_l_vcm"] < 2.20
    assert act_pn["bandwidth_3db"] > 3.5
    assert act_pn["dynamic_er_bar_db"] > 18.0

    tfln_mzi = simulate_mzi(
        MZIDesignConfig(
            core_material="LN_Xcut",
            film_height_um=0.60,
            slab_height_um=0.30,
            arm1_width_um=1.20,
            arm1_length_um=5000.0,
            delta_length_um=120.0,
            splitter_type="y_branch",
            span_nm=20.0,
        ),
        include_active_tuning=True,
        mechanism="pockels_eo",
        drive_scheme="push_pull",
        bias_values=[-4.0, 0.0, 4.0],
    )
    act_ln = tfln_mzi["active_tuning"]
    assert act_ln is not None
    assert 1.20 < act_ln["v_pi_l_vcm"] < 3.40
    assert act_ln["bandwidth_3db"] > 8.0
    assert act_ln["dynamic_er_bar_db"] > 20.0

    sin_ramzi = simulate_mzi(
        MZIDesignConfig(
            core_material="Si3N4",
            film_height_um=0.40,
            arm1_width_um=1.10,
            arm1_length_um=800.0,
            delta_length_um=90.0,
            splitter_type="directional_coupler",
            ramzi_enabled=True,
            ramzi_ring_radius_um=45.0,
            ramzi_ring_gap_um=0.25,
            span_nm=16.0,
        ),
        include_active_tuning=True,
        mechanism="thermo_optic",
        drive_type="power_mw",
        drive_scheme="single_arm",
        bias_values=[0.0, 40.0, 80.0],
    )
    assert sin_ramzi["ramzi"] is not None and sin_ramzi["ramzi"]["ring_Q_loaded"] > 2000
    assert sin_ramzi["active_tuning"]["p_pi_mw"] > 20.0
    assert sin_ramzi["active_tuning"]["bandwidth_3db"] > 2.0

    # 3. GDS round-trip recognition + Lumerical INTERCONNECT SPAR/OMM/.lsf + Copilot + HTTP + Agent/MCP
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        gds_mzi = export_mzi_gds(pn_mzi, tmp_path / "mzi_pn_test.gds")
        assert Path(gds_mzi["gds_path"]).is_file() and Path(gds_mzi["lyp_path"]).is_file()
        insp = analyze_uploaded_gds(gds_mzi["gds_path"])
        assert insp["extracted_geometry"]["topology"] == "mzi_interferometer"
        assert insp["extracted_geometry"]["is_non_ring"] is True

        ic_mzi = export_mzi_interconnect_bundle(pn_mzi, tmp_path / "mzi_ic_test")
        assert ic_mzi["passivity_verified"] is True
        assert Path(ic_mzi["spar_path"]).is_file() and Path(ic_mzi["omm_path"]).is_file()
        assert Path(ic_mzi["lsf_path"]).is_file() and Path(ic_mzi["zip_path"]).is_file()

        # Copilot EN + ZH MZI turns
        c_mzi_en = process_chat_turn(
            create_initial_session(lang="en"),
            "Design a 220 nm SOI 2x2 MMI push-pull PN MZI modulator and export GDS and INTERCONNECT",
            gds_export_dir=tmp_path,
        )
        assert c_mzi_en["ui_view"] == "mzi" and "mzi_result" in c_mzi_en
        assert "gds_export" in c_mzi_en and "interconnect_export" in c_mzi_en

        c_mzi_zh = process_chat_turn(
            create_initial_session(lang="zh"),
            "设计 Y 分支马赫曾德尔调制器",
            gds_export_dir=tmp_path,
        )
        assert c_mzi_zh["ui_view"] == "mzi" and c_mzi_zh["mzi_result"]["splitter"]["splitter_type"] == "y_branch"

        async def _check_mzi_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_mzi"
            try:
                st0, b0 = await _asgi_request("GET", "/")
                assert st0 == 200 and b"pill-mzi" in b0

                st1, b1 = await _asgi_request(
                    "POST",
                    "/api/design_mzi",
                    json_body={
                        "config": {"core_material": "Si", "film_height_um": 0.22, "slab_height_um": 0.09, "arm1_width_um": 0.48, "arm1_length_um": 1200.0, "delta_length_um": 70.0, "splitter_type": "directional_coupler"},
                        "include_active_tuning": True,
                        "mechanism": "si_pn_depletion",
                    },
                )
                d1 = json.loads(b1)
                assert st1 == 200 and d1["splitter"]["splitter_type"] == "directional_coupler"
                assert d1["active_tuning"]["v_pi_l_vcm"] > 0.3

                st2, b2 = await _asgi_request("POST", "/api/export_mzi_gds", json_body={"mzi_result": d1})
                assert st2 == 200 and "gds_download_url" in json.loads(b2)

                st3, b3 = await _asgi_request("POST", "/api/export_mzi_interconnect", json_body={"mzi_result": d1})
                d3 = json.loads(b3)
                assert st3 == 200 and d3["passivity_verified"] is True and "zip_download_url" in d3
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_mzi_http())

    a_mzi = agent_design_mzi({"mat": "Si", "h_um": 0.22, "slab_um": 0.09, "splitter": "mmi_2x2", "l1_um": 1200.0, "dl_um": 80.0, "export_gds": True})
    assert a_mzi["tuning"]["V_pi_L_Vcm"] > 0.3 and Path(a_mzi["gds"]).is_file()

    mcp_mzi = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 114,
        "method": "tools/call",
        "params": {
            "name": "microring_design_mzi",
            "arguments": {"mat": "LN_Xcut", "h_um": 0.60, "slab_um": 0.30, "w_um": 1.20, "splitter": "y_branch", "l1_um": 4000.0, "dl_um": 100.0, "export_interconnect": True},
        },
    })
    assert mcp_mzi is not None and not mcp_mzi["result"]["isError"]
    mzi_txt = mcp_mzi["result"]["content"][0]["text"]
    assert len(mzi_txt) < 620, f"MCP design_mzi too verbose ({len(mzi_txt)} chars): {mzi_txt}"


def test_eom_electrode_pn_tcad_and_thermal() -> None:
    assert {"gsg_cpw", "t_rail_cpw", "gs_coplanar", "vertical_microstrip", "lumped_ring_gsg"}.issubset(EOM_ELECTRODE_CATALOG.keys())
    assert {
        "x_cut_ln", "y_cut_ln", "z_cut_ln",
        "x_cut_lt", "z_cut_lt",
        "a_cut_bto_si", "c_cut_bto", "inplane_poled_pzt",
        "c_plane_6mm", "a_plane_6mm", "cubic_001_43m", "cubic_110_43m",
    }.issubset(EO_WAFER_CUT_CATALOG.keys())
    assert {"lateral_pn", "l_shaped_pn", "u_shaped_pn", "pin_diode"}.issubset(PN_JUNCTION_CATALOG.keys())
    assert {"top_heater", "deep_trench", "undercut_suspended", "doped_si_rib"}.issubset(THERMAL_STRUCTURE_CATALOG.keys())

    # 0. Exact 3D Crystal-Tensor EO Wafer Orientation & In-Plane Azimuth Finder
    wo_xln = analyze_eo_wafer_orientation(core_material="LN_Xcut", wafer_cut="x_cut_ln", polarization="TE0")
    assert wo_xln["metrics"]["optimal_azimuth_deg"] == 0.0
    assert abs(wo_xln["metrics"]["r_eff_optimal_pm_per_v"] - 30.9) < 0.2
    assert abs(wo_xln["angular_sweep"]["r_eff_pm_per_v"][90] - (-6.8)) < 0.2   # 90 deg rotates to -r22!
    assert abs(wo_xln["angular_sweep"]["r_eff_pm_per_v"][180] - (-30.9)) < 0.2  # 180 deg flips sign -> unsplit ring cancels!
    assert wo_xln["metrics"]["ring_unsplit_efficiency_pct"] < 1.0
    assert wo_xln["metrics"]["ring_split_pushpull_efficiency_pct"] > 60.0

    # Thin-Film Lithium Tantalate (X-cut TFLT, 3m): ~30.5 pm/V along Y (phi=0) with 19x lower birefringence than X-cut TFLN!
    wo_xlt = analyze_eo_wafer_orientation(core_material="LT_Xcut", wafer_cut="x_cut_lt", polarization="TE0")
    assert wo_xlt["metrics"]["optimal_azimuth_deg"] == 0.0
    assert abs(wo_xlt["metrics"]["r_eff_optimal_pm_per_v"] - 30.5) < 0.2
    assert wo_xlt["metrics"]["birefringence_span_dn"] < 0.006
    assert wo_xln["metrics"]["birefringence_span_dn"] > 10.0 * wo_xlt["metrics"]["birefringence_span_dn"]

    # Epitaxial a-oriented BTO-on-Si (4mm): giant shear r42=360 pm/V peaks near diagonal phi~51 deg (|| Si [110] flat), >5x stronger than phi=0!
    wo_bto = analyze_eo_wafer_orientation(core_material="BTO", wafer_cut="a_cut_bto_si", polarization="TE0")
    assert 42.0 <= wo_bto["metrics"]["optimal_azimuth_deg"] <= 56.0
    assert abs(wo_bto["metrics"]["r_eff_optimal_pm_per_v"]) > 250.0
    assert abs(wo_bto["angular_sweep"]["r_eff_pm_per_v"][0]) < 60.0

    # Lanthanide-seeded MPB PZT (4mm electrode-self-poled, Alexander Nat. Commun. 2018): clamped RF r_eff = 67 pm/V -> 100% unsplit 360 deg ring!
    wo_pzt = analyze_eo_wafer_orientation(core_material="PZT", wafer_cut="inplane_poled_pzt", polarization="TE0")
    assert abs(wo_pzt["metrics"]["r_eff_optimal_pm_per_v"] - 67.0) < 1.0
    assert wo_pzt["metrics"]["ring_unsplit_efficiency_pct"] > 99.0

    # Cubic -43m (001) 3C-SiC: [100] cleavage (0 deg) is dead (r_eff=0), [110] SEMI flat (45/135 deg) peaks at |r41|=2.7 pm/V!
    wo_3c = analyze_eo_wafer_orientation(core_material="3C-SiC", wafer_cut="cubic_001_43m", polarization="TE0")
    assert abs(wo_3c["angular_sweep"]["r_eff_pm_per_v"][0]) < 1e-6
    assert wo_3c["metrics"]["optimal_azimuth_deg"] in (45.0, 135.0)
    assert abs(abs(wo_3c["metrics"]["r_eff_optimal_pm_per_v"]) - 2.7) < 0.1

    # C-Plane 6mm Wurtzite AlN & ScAlN (Yang et al., Nat. Commun. 15, 6168, 2024):
    # Opposite-sign AlN r33=+1.50 / r13=-0.92 pm/V; no r33 gain over AlN at <=20% Sc; r13 flips sign near ~16% Sc; enhanced at >=30% Sc!
    wo_aln_te = analyze_eo_wafer_orientation(core_material="AlN", wafer_cut="c_plane_6mm", polarization="TE0")
    wo_aln_tm = analyze_eo_wafer_orientation(core_material="AlN", wafer_cut="c_plane_6mm", polarization="TM0")
    wo_sc10_tm = analyze_eo_wafer_orientation(core_material="ScAlN_10", wafer_cut="c_plane_6mm", polarization="TM0")
    wo_scaln = analyze_eo_wafer_orientation(core_material="ScAlN_20", wafer_cut="c_plane_6mm", polarization="TM0")
    wo_sc20_te = analyze_eo_wafer_orientation(core_material="ScAlN_20", wafer_cut="c_plane_6mm", polarization="TE0")
    wo_sc30_tm = analyze_eo_wafer_orientation(core_material="ScAlN_30", wafer_cut="c_plane_6mm", polarization="TM0")
    assert abs(wo_aln_tm["metrics"]["r_eff_optimal_pm_per_v"] - 1.50) < 0.05
    assert abs(wo_aln_te["metrics"]["r_eff_optimal_pm_per_v"] - (-0.92)) < 0.05
    assert abs(wo_sc10_tm["metrics"]["r_eff_optimal_pm_per_v"]) < abs(wo_aln_tm["metrics"]["r_eff_optimal_pm_per_v"])
    assert abs(wo_scaln["metrics"]["r_eff_optimal_pm_per_v"]) < abs(wo_aln_tm["metrics"]["r_eff_optimal_pm_per_v"])
    assert wo_sc20_te["metrics"]["r_eff_optimal_pm_per_v"] > 0.0  # r13 flips from negative (AlN) to positive above ~16% Sc!
    assert wo_sc30_tm["metrics"]["r_eff_optimal_pm_per_v"] > 1.80
    assert wo_scaln["metrics"]["ring_unsplit_efficiency_pct"] > 99.0

    # 1. RF Traveling-Wave GSG CPW + Azimuthal Rotation Penalty + Slow-Wave T-Rail CPW
    rf_gsg = design_eom_electrode(
        EOMElectrodeConfig(
            electrode_topology="gsg_cpw",
            core_material="LN_Xcut",
            substrate_type="hr_si",
            electrode_gap_um=5.0,
            active_length_um=5000.0,
            run_gap_sweep=True,
        )
    )
    assert 47.0 <= rf_gsg["metrics"]["Z0_ohm"] <= 54.0
    assert 1.5 <= rf_gsg["metrics"]["V_pi_L_Vcm"] <= 3.2
    assert rf_gsg["metrics"]["f_3dBo_GHz"] >= 60.0
    assert rf_gsg["field_map"] is not None and len(rf_gsg["field_map"]["e_mag_v_per_um"]) > 20
    assert rf_gsg["wafer_orientation"]["metrics"]["active_azimuth_deg"] == 0.0

    # Rotating X-cut TFLN waveguide by 90 deg (propagating along Z instead of Y) switches r33 -> r22 and degrades V_pi*L by >3.5x!
    rf_misaligned = design_eom_electrode(
        EOMElectrodeConfig(
            electrode_topology="gsg_cpw",
            core_material="LN_Xcut",
            waveguide_azimuth_deg=90.0,
            substrate_type="hr_si",
            electrode_gap_um=5.0,
            active_length_um=5000.0,
            run_gap_sweep=False,
        )
    )
    assert rf_misaligned["metrics"]["V_pi_L_Vcm"] > 3.5 * rf_gsg["metrics"]["V_pi_L_Vcm"]
    assert bool(rf_misaligned["wafer_orientation"]["mismatch_warning"])

    rf_trail = design_eom_electrode(
        EOMElectrodeConfig(
            electrode_topology="t_rail_cpw",
            core_material="LN_Xcut",
            substrate_type="quartz",
            electrode_gap_um=5.0,
            active_length_um=5000.0,
            run_gap_sweep=False,
        )
    )
    assert 47.0 <= rf_trail["metrics"]["Z0_ohm"] <= 54.5
    assert rf_trail["dimensions"]["t_rail_length_um"] > 1.0
    assert rf_trail["metrics"]["f_3dBo_GHz"] >= 80.0

    # Giant-Pockels BTO & PZT RF EOM Electrodes (ultra-sub-V*cm modulation efficiency!)
    rf_bto = design_eom_electrode(
        EOMElectrodeConfig(
            electrode_topology="gsg_cpw",
            core_material="BTO",
            substrate_type="hr_si",
            film_height_um=0.35,
            slab_height_um=0.12,
            waveguide_width_um=0.90,
            electrode_gap_um=4.0,
            active_length_um=1500.0,
            run_gap_sweep=False,
        )
    )
    assert rf_bto["metrics"]["V_pi_L_Vcm"] < 0.65
    assert 42.0 <= rf_bto["wafer_orientation"]["metrics"]["active_azimuth_deg"] <= 56.0

    rf_pzt = design_eom_electrode(
        EOMElectrodeConfig(
            electrode_topology="gsg_cpw",
            core_material="PZT",
            substrate_type="hr_si",
            film_height_um=0.32,
            slab_height_um=0.10,
            waveguide_width_um=0.85,
            electrode_gap_um=4.0,
            active_length_um=1500.0,
            run_gap_sweep=False,
        )
    )
    assert rf_pzt["metrics"]["V_pi_L_Vcm"] < 1.65

    # 2. 2D Nonlinear Poisson-Boltzmann Silicon PN Doping TCAD (Lateral vs L-Shaped)
    pn_lat = simulate_pn_doping_tcad(
        PNDopingTCADConfig(
            junction_type="lateral_pn",
            bias_voltages_v=[0.0, -1.5, -3.0, -4.5],
            map_bias_v=-3.0,
        )
    )
    pn_l = simulate_pn_doping_tcad(
        PNDopingTCADConfig(
            junction_type="l_shaped_pn",
            bias_voltages_v=[0.0, -1.5, -3.0, -4.5],
            map_bias_v=-3.0,
        )
    )
    # C_j(V) monotonically decreases with reverse bias as depletion region widens
    cjs_lat = [s["cj_ff_per_um"] for s in pn_lat["states"]]
    assert cjs_lat[0] > cjs_lat[1] > cjs_lat[2] > cjs_lat[3]
    assert 0.15 <= pn_lat["metrics"]["Cj_bias_fF_per_um"] <= 0.45
    assert 0.35 <= pn_lat["metrics"]["R_series_ohm_cm"] <= 2.50
    assert pn_lat["metrics"]["f_RC_intrinsic_GHz"] > 25.0
    # L-shaped PN increases optical overlap -> strictly lower V_pi*L and V_pi*L*alpha than lateral PN
    assert pn_l["metrics"]["V_pi_L_Vcm"] < pn_lat["metrics"]["V_pi_L_Vcm"]
    assert pn_l["metrics"]["V_pi_L_alpha_V_dB"] < pn_lat["metrics"]["V_pi_L_alpha_V_dB"]

    # 3. 2D Steady-State + Crank-Nicolson Transient Thermal FEM
    th_top = simulate_thermal_phase_shifter(ThermalSimConfig(thermal_structure="top_heater", core_material="Si"))
    th_dop = simulate_thermal_phase_shifter(ThermalSimConfig(thermal_structure="doped_si_rib", core_material="Si"))
    th_tr = simulate_thermal_phase_shifter(ThermalSimConfig(thermal_structure="deep_trench", core_material="Si"))
    th_uc = simulate_thermal_phase_shifter(ThermalSimConfig(thermal_structure="undercut_suspended", core_material="Si"))
    assert th_tr["metrics"]["P_pi_mW"] < th_top["metrics"]["P_pi_mW"]
    assert th_dop["metrics"]["tau_thermal_us"] < th_top["metrics"]["tau_thermal_us"]
    assert th_tr["metrics"]["crosstalk_at_neighbor_pct"] < th_top["metrics"]["crosstalk_at_neighbor_pct"]
    assert th_uc["metrics"]["P_pi_mW"] < 2.5 and th_uc["metrics"]["P_pi_mW"] < 0.15 * th_top["metrics"]["P_pi_mW"]
    assert th_top["metrics"]["t_rise_10_90_us"] > 2.0 and th_top["metrics"]["t_fall_90_10_us"] > 2.0

    # 4. Cleanroom .GDS + .S2P/TCAD Bundles + Copilot (EN + ZH) + HTTP + Agent/MCP
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        gds_rf = export_eom_electrode_gds(rf_trail, tmp_path / "eom_trail.gds")
        assert Path(gds_rf["gds_path"]).is_file() and Path(gds_rf["lyp_path"]).is_file()
        insp_rf = analyze_uploaded_gds(gds_rf["gds_path"])
        assert insp_rf["extracted_geometry"]["topology"] == "eom_traveling_wave"

        b_rf = export_eom_rf_interconnect_bundle(rf_trail, tmp_path / "rf_bundle")
        assert Path(b_rf["s2p_path"]).is_file() and Path(b_rf["zip_path"]).is_file()

        gds_pn = export_pn_doping_gds(pn_l, tmp_path / "si_pn_l.gds")
        assert {5, 6, 11, 12}.issubset(set(gds_pn["layers"]))
        b_pn = export_tcad_data_bundle(pn_l, tmp_path / "pn_bundle")
        assert Path(b_pn["zip_path"]).is_file()

        gds_th = export_thermal_shifter_gds(th_tr, tmp_path / "th_trench.gds")
        assert 40 in gds_th["layers"]

        c_rf = process_chat_turn(
            create_initial_session(lang="en"),
            "Design slow-wave T-rail EOM electrode on quartz X-cut TFLN and export GDS",
            gds_export_dir=tmp_path,
        )
        assert c_rf["ui_view"] == "eom" and c_rf["eom_result"]["resolved_topology"] == "t_rail_cpw"
        assert "gds_export" in c_rf

        c_pn_zh = process_chat_turn(
            create_initial_session(lang="zh"),
            "仿真硅基 L 型 PN 掺杂结并导出 GDS",
            gds_export_dir=tmp_path,
        )
        assert c_pn_zh["ui_view"] == "eom" and c_pn_zh["eom_result"]["mode"] == "pn_doping_tcad"
        assert "gds_export" in c_pn_zh

        c_th = process_chat_turn(
            create_initial_session(lang="en"),
            "Run undercut thermal phase shifter transient simulation",
            gds_export_dir=tmp_path,
        )
        assert c_th["ui_view"] == "eom" and c_th["eom_result"]["mode"] == "thermal_fem"

        c_wo = process_chat_turn(
            create_initial_session(lang="en"),
            "eo need to find wafer orientation for X-cut TFLN",
            gds_export_dir=tmp_path,
        )
        assert c_wo["ui_view"] == "eom" and c_wo["eom_result"]["mode"] == "wafer_orientation"
        assert c_wo["eom_result"]["metrics"]["optimal_azimuth_deg"] == 0.0

        c_bto = process_chat_turn(
            create_initial_session(lang="en"),
            "find BTO wafer orientation on Si",
            gds_export_dir=tmp_path,
        )
        assert c_bto["ui_view"] == "eom" and c_bto["eom_result"]["mode"] == "wafer_orientation"
        assert abs(c_bto["eom_result"]["metrics"]["r_eff_optimal_pm_per_v"]) > 250.0
        assert c_bto["eom_result"]["metrics"]["eo_overlap_source"] == "solved_2d_fem_cross_section"

        # 5. Strict User-Suggested Parameter Calculation (Zero Preset Lock-In)
        wo_g32 = analyze_eo_wafer_orientation(
            core_material="LT_Xcut",
            film_height_um=0.48,
            slab_height_um=0.18,
            waveguide_width_um=1.05,
            electrode_gap_um=3.2,
            eo_overlap_factor=None,
        )
        wo_g64 = analyze_eo_wafer_orientation(
            core_material="LT_Xcut",
            film_height_um=0.48,
            slab_height_um=0.18,
            waveguide_width_um=1.05,
            electrode_gap_um=6.4,
            eo_overlap_factor=None,
        )
        assert wo_g32["metrics"]["eo_overlap_source"] == "solved_2d_fem_cross_section"
        assert wo_g32["metrics"]["V_pi_L_optimal_Vcm"] < wo_g64["metrics"]["V_pi_L_optimal_Vcm"]

        rf_pzt_custom = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="gsg_cpw",
                core_material="PZT",
                substrate_type="hr_si",
                film_height_um=0.40,
                slab_height_um=0.12,
                waveguide_width_um=0.95,
                electrode_gap_um=4.0,
                active_length_um=1500.0,
                custom_r33_pm_v=220.0,
                run_gap_sweep=False,
            )
        )
        assert abs(rf_pzt_custom["metrics"]["r_eff_pm_per_v"] - 220.0) < 0.5
        assert rf_pzt_custom["metrics"]["V_pi_L_Vcm"] < 0.65 * rf_pzt["metrics"]["V_pi_L_Vcm"]

        th_custom_dndt = simulate_thermal_phase_shifter(
            ThermalSimConfig(
                thermal_structure="top_heater",
                core_material="Si",
                custom_dn_dt_per_k=3.72e-4,
            )
        )
        assert abs(th_custom_dndt["metrics"]["P_pi_mW"] - 0.5 * th_top["metrics"]["P_pi_mW"]) < 1.2

        c_user_bto = process_chat_turn(
            create_initial_session(lang="en"),
            "BTO EOM electrode H=420 nm, slab=150 nm, W=1.05 um, gap=3.2 um, L=2 mm, r42=600 pm/V",
            gds_export_dir=tmp_path,
        )
        assert c_user_bto["ui_view"] == "eom" and c_user_bto["eom_result"]["mode"] == "rf_electrode"
        u_cfg = c_user_bto["eom_result"]["config"]
        assert abs(u_cfg["film_height_um"] - 0.42) < 1e-4
        assert abs(u_cfg["slab_height_um"] - 0.15) < 1e-4
        assert abs(u_cfg["waveguide_width_um"] - 1.05) < 1e-4
        assert abs(u_cfg["electrode_gap_um"] - 3.2) < 1e-4
        assert abs(u_cfg["active_length_um"] - 2000.0) < 1e-2
        assert abs(u_cfg["custom_r51_pm_v"] - 600.0) < 1e-3
        assert abs(c_user_bto["eom_result"]["metrics"]["r_eff_pm_per_v"]) > 400.0
        assert c_user_bto["eom_result"]["metrics"]["f_3dBo_GHz"] > c_user_bto["eom_result"]["metrics"]["f_3dBe_GHz"] > 5.0
        assert "limiting_mechanism" in c_user_bto["eom_result"]["bandwidth_analysis"]

        # 6. Modulator Bandwidth Decomposition + Microring Modulator CMT Optical Peaking
        mrm_slope = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="lumped_ring_gsg",
                core_material="PZT",
                ring_radius_um=30.0,
                racetrack_straight_um=0.0,
                active_length_um=188.5,
                ring_loaded_q=12000.0,
                ring_detuning_norm=0.57735,
                run_gap_sweep=False,
            )
        )
        mrm_peaked = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="lumped_ring_gsg",
                core_material="PZT",
                ring_radius_um=30.0,
                racetrack_straight_um=0.0,
                active_length_um=188.5,
                ring_loaded_q=12000.0,
                ring_detuning_norm=1.45,
                run_gap_sweep=False,
            )
        )
        assert mrm_peaked["bandwidth_analysis"]["optical_peaking_dBe"] > 0.5
        assert mrm_peaked["metrics"]["f_3dBe_GHz"] > 1.35 * mrm_slope["metrics"]["f_3dBe_GHz"]
        assert pn_lat["states"][-1]["f_tw_3dbo_ghz"] > pn_lat["states"][0]["f_tw_3dbo_ghz"]

        c_bw = process_chat_turn(
            create_initial_session(lang="en"),
            "calculate bandwidth of BTO microring modulator Q=12000 detuning=1.4",
            gds_export_dir=tmp_path,
        )
        assert c_bw["ui_view"] == "eom" and c_bw["eom_result"]["resolved_topology"] == "lumped_ring_gsg"
        assert c_bw["eom_result"]["metrics"]["f_3dBe_GHz"] > 10.0

        # Sub-THz 300-GHz LN Slow-Wave T-Rail physics + Bragg cutoff + Cherenkov contrast + 3D GDS DRC/LVS check
        trail_300_qtz = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="t_rail_cpw",
                core_material="LN_Xcut",
                substrate_type="quartz",
                metal_thickness_um=1.50,
                t_rail_period_um=25.0,
                active_length_um=4500.0,
                max_freq_ghz=360.0,
                run_gap_sweep=False,
            )
        )
        m300 = trail_300_qtz["metrics"]
        assert 49.0 <= m300["Z0_ohm"] <= 51.0
        assert abs(m300["n_RF"] - m300["n_g_opt"]) < 0.015
        assert m300["alpha_RF_40GHz_dB_per_cm"] < 2.0
        assert m300["f_3dBe_GHz"] >= 300.0 and m300["S21_EO_300GHz_dBe"] >= -3.0
        assert m300["alpha_cherenkov_300GHz_dB_per_cm"] == 0.0
        assert len(trail_300_qtz["field_map"]["stem_boxes_um"]) == 4

        trail_300_coarse = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="t_rail_cpw",
                core_material="LN_Xcut",
                substrate_type="quartz",
                metal_thickness_um=1.50,
                t_rail_period_um=220.0,
                active_length_um=4500.0,
                max_freq_ghz=360.0,
                run_gap_sweep=False,
            )
        )
        assert trail_300_coarse["metrics"]["f_bragg_cutoff_GHz"] < 340.0
        assert trail_300_coarse["metrics"]["f_3dBe_GHz"] < 300.0
        assert trail_300_coarse["metrics"]["limiting_mechanism"] == "bragg_periodic_cutoff"

        trail_300_hrsi = design_eom_electrode(
            EOMElectrodeConfig(
                electrode_topology="t_rail_cpw",
                core_material="LN_Xcut",
                substrate_type="hr_si",
                metal_thickness_um=1.50,
                t_rail_period_um=25.0,
                active_length_um=4500.0,
                max_freq_ghz=360.0,
                run_gap_sweep=False,
            )
        )
        assert trail_300_hrsi["metrics"]["alpha_cherenkov_300GHz_dB_per_cm"] > 2.0
        assert trail_300_hrsi["metrics"]["f_3dBe_GHz"] < m300["f_3dBe_GHz"]

        import gdstk

        gds_300 = export_eom_electrode_gds(trail_300_qtz, tmp_path / "trail_300ghz_drc.gds")
        lib_300 = gdstk.read_gds(gds_300["gds_path"])
        top_300 = lib_300.top_level()[0]
        from shapely.geometry import Point as _ShpPoint, Polygon as _ShpPoly
        from shapely.ops import unary_union as _shp_union

        def _lyr_geoms(ln: int):
            ps = [_ShpPoly(p.points) for p in top_300.get_polygons() if p.layer == ln and len(p.points) >= 3]
            if not ps:
                return []
            u = _shp_union(ps)
            return list(u.geoms) if hasattr(u, "geoms") else [u]

        core_u = _shp_union(_lyr_geoms(1))
        m1_list = _lyr_geoms(11)
        via_list = _lyr_geoms(12)
        m2_list = _lyr_geoms(13)
        m1_u = _shp_union(m1_list)
        assert m1_u.intersection(core_u).area == 0.0  # Zero Metal-1 overlap over optical waveguide cores!
        nodes_3d = [("M1", g) for g in m1_list] + [("VIA", g) for g in via_list] + [("M2", g) for g in m2_list]
        adj_3d = {i: set() for i in range(len(nodes_3d))}
        for i_n in range(len(nodes_3d)):
            for j_n in range(i_n + 1, len(nodes_3d)):
                ti, gi = nodes_3d[i_n]
                tj, gj = nodes_3d[j_n]
                if (ti == tj or "VIA" in (ti, tj)) and gi.intersects(gj):
                    adj_3d[i_n].add(j_n)
                    adj_3d[j_n].add(i_n)
        xm_chk = 0.5 * (m1_u.bounds[0] + m1_u.bounds[2])
        sig_idx = next(i for i, (t, g) in enumerate(nodes_3d) if t == "M1" and g.contains(_ShpPoint(xm_chk, 0.0)))
        d300 = trail_300_qtz["dimensions"]
        yg_chk = 0.5 * d300["signal_width_um"] + d300["trunk_gap_um"] + 20.0
        gnd_hi_idx = next(i for i, (t, g) in enumerate(nodes_3d) if t == "M1" and g.contains(_ShpPoint(xm_chk, +yg_chk)))
        gnd_lo_idx = next(i for i, (t, g) in enumerate(nodes_3d) if t == "M1" and g.contains(_ShpPoint(xm_chk, -yg_chk)))
        vis_3d = {sig_idx}
        stk_3d = [sig_idx]
        while stk_3d:
            cur_n = stk_3d.pop()
            for nb_n in adj_3d[cur_n]:
                if nb_n not in vis_3d:
                    vis_3d.add(nb_n)
                    stk_3d.append(nb_n)
        assert gnd_hi_idx not in vis_3d and gnd_lo_idx not in vis_3d  # Zero 3D Signal-to-Ground electrical short!

        c_300 = process_chat_turn(
            create_initial_session(lang="en"),
            "Design a 300 GHz LN T-shape electrode modulator",
            gds_export_dir=tmp_path,
        )
        assert c_300["ui_view"] == "eom" and c_300["eom_result"]["resolved_topology"] == "t_rail_cpw"
        assert c_300["eom_result"]["config"]["substrate_type"] == "quartz"
        assert c_300["eom_result"]["metrics"]["f_3dBe_GHz"] >= 300.0

        async def _check_eom_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_eom"
            try:
                st0, b0 = await _asgi_request("GET", "/")
                assert st0 == 200 and b"pill-eom" in b0 and b"view-eom" in b0

                st1, b1 = await _asgi_request(
                    "POST",
                    "/api/eom_multiphysics",
                    json_body={"mode": "rf_electrode", "electrode_topology": "gsg_cpw", "core_material": "LN_Xcut", "run_gap_sweep": False},
                )
                d1 = json.loads(b1)
                assert st1 == 200 and d1["mode"] == "rf_electrode" and 46.0 <= d1["metrics"]["Z0_ohm"] <= 55.0

                st2, b2 = await _asgi_request("POST", "/api/export_eom_multiphysics_gds", json_body={"mode": "rf_electrode", "sim_result": d1})
                assert st2 == 200 and "gds_download_url" in json.loads(b2)

                st3, b3 = await _asgi_request("POST", "/api/export_eom_multiphysics_bundle", json_body={"mode": "rf_electrode", "sim_result": d1})
                assert st3 == 200 and "zip_download_url" in json.loads(b3)

                st4, b4 = await _asgi_request(
                    "POST",
                    "/api/eom_multiphysics",
                    json_body={"mode": "pn_doping", "junction_type": "lateral_pn", "bias_voltages_v": "0, -2, -4"},
                )
                assert st4 == 200 and json.loads(b4)["mode"] == "pn_doping_tcad"

                st5, b5 = await _asgi_request(
                    "POST",
                    "/api/eom_multiphysics",
                    json_body={"mode": "thermal_fem", "thermal_structure": "deep_trench", "core_material": "Si"},
                )
                assert st5 == 200 and json.loads(b5)["mode"] == "thermal_fem"

                st6, b6 = await _asgi_request(
                    "POST",
                    "/api/eom_multiphysics",
                    json_body={"mode": "wafer_orientation", "core_material": "3C-SiC", "wafer_cut": "cubic_001_43m", "polarization": "TE0"},
                )
                d6 = json.loads(b6)
                assert st6 == 200 and d6["mode"] == "wafer_orientation" and d6["metrics"]["optimal_azimuth_deg"] in (45.0, 135.0)
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_eom_http())

    a_rf = agent_eom_multiphysics({"mode": "rf_electrode", "topology": "gsg_cpw", "mat": "LN_Xcut", "export_gds": True})
    assert 46.0 <= a_rf["Z0_ohm"] <= 55.0 and Path(a_rf["gds"]).is_file()

    a_wo = agent_eom_multiphysics({"mode": "wafer_orientation", "mat": "LN_Xcut", "wafer_cut": "x_cut_ln"})
    assert a_wo["opt_azimuth_deg"] == 0.0 and a_wo["ring_unsplit_pct"] < 1.0

    mcp_eom = handle_mcp_request({
        "jsonrpc": "2.0",
        "id": 115,
        "method": "tools/call",
        "params": {
            "name": "microring_eom_multiphysics",
            "arguments": {"mode": "thermal_fem", "structure": "undercut_suspended", "mat": "Si", "export_gds": True},
        },
    })
    assert mcp_eom is not None and not mcp_eom["result"]["isError"]
    eom_txt = mcp_eom["result"]["content"][0]["text"]
    assert len(eom_txt) < 620, f"MCP eom_multiphysics too verbose ({len(eom_txt)} chars): {eom_txt}"


def test_foundry_pdk_drc_lvs_and_cutline_solver() -> None:
    assert len(FOUNDRY_PDK_CATALOG) == 6
    st = agent_status()
    assert "pdks" in st and len(st["pdks"]) == 6

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. NDA-safe CSV PDK export & reload round-trip
        csv_dir = tmp_path / "pdk_csv"
        exp_csv = export_pdk_csv_tables("gsip_soi220", csv_dir)
        assert Path(exp_csv["files"]["process_layers"]).is_file() and Path(exp_csv["files"]["drc_rules"]).is_file()
        pdk_reloaded = load_pdk_from_csv_dir(csv_dir, base_pdk_key="gsip_soi220")
        assert "Custom CSV PDK" in pdk_reloaded["name_en"]
        assert pdk_reloaded["layers"]["core"][:2] == get_foundry_pdk("gsip_soi220")["layers"]["core"][:2]

        # 2. Build Co-Integrated Dual-Drive PN + TiN Heater Ring Modulator (`GSG` North + `H1/H2` South)
        ring_gds = tmp_path / "pn_heater_gsip.gds"
        bld = build_pn_heater_ring_modulator_gds(
            ring_gds,
            pdk="gsip_soi220",
            ring_radius_um=12.0,
            gap_um=0.20,
            apply_slab_fillets=True,
            verify_drc_lvs=True,
        )
        assert ring_gds.is_file() and Path(bld["lyp_path"]).is_file()
        drc = bld["drc"]
        lvs = bld["lvs"]
        assert drc["drc_clean"] is True, f"Unexpected DRC violations: {drc['violations']}"
        assert Path(drc["lyrdb_path"]).is_file() and "<report-database>" in Path(drc["lyrdb_path"]).read_text()
        assert lvs["lvs_clean"] is True, f"Unexpected LVS violations: {lvs}"
        assert lvs["floating_via_count"] == 0
        assert len(lvs["short_violations"]) == 0
        assert lvs["total_nets"] >= 3

        # 3. Deliberate DRC & 3D LVS Failure Injection (must detect narrow core AND S-to-G1 metal short!)
        import gdstk

        bad_lib = gdstk.read_gds(str(ring_gds))
        bad_top = bad_lib.top_level()[0]
        core_ld = get_foundry_pdk("gsip_soi220")["layers"]["core"]
        m2_ld = get_foundry_pdk("gsip_soi220")["layers"]["metal2"]
        # Inject illegal 70 nm narrow core sliver (< 140 nm min width)
        bad_top.add(gdstk.rectangle((-25.0, -5.0), (-24.93, 5.0), layer=core_ld[0], datatype=core_ld[1]))
        # Inject Metal-2 bridge shorting G1 (-100, 74) to S (0, 74)
        bad_top.add(gdstk.rectangle((-105.0, 68.0), (5.0, 80.0), layer=m2_ld[0], datatype=m2_ld[1]))
        bad_gds = tmp_path / "pn_heater_broken.gds"
        bad_lib.write_gds(str(bad_gds))

        bad_drc = run_gds_polygon_drc(bad_gds, pdk="gsip_soi220")
        bad_lvs = extract_3d_electrical_lvs(bad_gds, pdk="gsip_soi220")
        assert bad_drc["drc_clean"] is False and bad_drc["total_violations"] >= 1
        assert bad_lvs["lvs_clean"] is False and len(bad_lvs["short_violations"]) >= 1

        # 4. Native Own-Solver GDS Cutline Layer Builder (10-pt index probe + Maxwell + PB PN + Thermal FEM)
        cut = solve_gds_cutline_multiphysics(ring_gds, pdk="gsip_soi220", wavelength_nm=1550.0)
        assert len(cut["index_probe_10pt"]) == 10
        assert 2.10 <= cut["eigenmode_2d_fem"]["n_eff"] <= 2.85
        assert "pn_tcad_2d_fem" in cut and 0.4 <= cut["pn_tcad_2d_fem"]["V_pi_L_Vcm"] <= 4.5
        assert "thermal_2d_fem" in cut and cut["thermal_2d_fem"]["pn_contact_heat_stealing_pct"] > 5.0

        # 5. Export MRR with PDK + Acute Rib-Slab Wedge Fillets + Thermal Galerkin Flux Conservation
        pdk_mrr = export_mrr_gds_with_pdk(
            MRRDesignConfig(topology="racetrack_ad", core_material="Si", film_height_um=0.22, slab_height_um=0.09, ring_radius_um=14.0, gap_thru_um=0.20, gap_drop_um=0.20),
            tmp_path / "mrr_cornerstone.gds",
            pdk="cornerstone_soi220",
            conformal_rib_slab=True,
            run_drc=True,
        )
        assert pdk_mrr["drc"]["drc_clean"] is True

        th_nosink = simulate_thermal_phase_shifter(ThermalSimConfig(core_material="Si", slab_height_um=0.09, include_pn_contact_sinking=False))
        th_sink = simulate_thermal_phase_shifter(ThermalSimConfig(core_material="Si", slab_height_um=0.09, include_pn_contact_sinking=True))
        assert th_sink["metrics"]["P_pi_mW"] > 1.06 * th_nosink["metrics"]["P_pi_mW"]
        assert th_sink["metrics"]["pn_contact_heat_stealing_pct"] > 6.0
        assert abs(th_sink["metrics"]["flux_balance_ratio"] - 1.0) < 0.03

        coint = simulate_cointegrated_pn_heater_ring(ring_radius_um=12.0, gap_um=0.18, drive_vpp=2.4)
        assert coint["metrics"]["f_3dB_EO_GHz"] > 9.5 and coint["metrics"]["f_RC_GHz"] > 25.0 and coint["metrics"]["OMA_normalized"] > 0.20, f"Got {coint['metrics']}"


def test_prism_closure_audit_and_real_fem_optimizer() -> None:
    assert set(PRISM_PROBLEM_CATALOG.keys()) == {"pn_ring_modulator", "high_er_pulley_mrr", "low_vpil_eom"}

    # 1. Physics Closure Audit (Q-budget + Unitary Passivity + Core/Slab Perturbation Split)
    aud = audit_mrr_and_pn_physics_closure(
        MRRDesignConfig(topology="point_circular_ad", core_material="Si", film_height_um=0.22, slab_height_um=0.09, ring_radius_um=12.0, gap_thru_um=0.22, gap_drop_um=0.24),
        pn_cfg=PNDopingTCADConfig(bias_voltages_v=[0.0, -2.0]),
    )
    assert aud["closure_pass"] is True, f"Physics closure audit failed: {aud}"
    assert aud["q_budget"]["q_closure_error_pct"] < 6.0
    assert aud["unitary_passivity"]["max_thru_plus_drop_power"] <= 1.0005
    assert aud["perturbation_closure"] is not None
    assert aud["perturbation_closure"]["perturbation_closure_error_pct"] < 6.0

    # 2. Closed-Loop Prediction-Gated Real-2D-FEM Optimizer + Auditable journal.jsonl
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        opt_pn = run_prism_closed_loop_optimizer(
            problem_type="pn_ring_modulator",
            max_iterations=6,
            seed=42,
            output_dir=tmp_path,
        )
        assert opt_pn["iterations_run"] == 6
        assert opt_pn["best_design"]["display_fom"] >= opt_pn["initial_design"]["display_fom"]
        j_path = Path(opt_pn["journal_jsonl_path"])
        assert j_path.is_file()
        lines = [json.loads(ln) for ln in j_path.read_text(encoding="utf-8").strip().splitlines()]
        assert len(lines) == 6 and "predicted_sigma" in lines[1]

        opt_pulley = run_prism_closed_loop_optimizer(
            problem_type="high_er_pulley_mrr",
            max_iterations=6,
            seed=7,
            output_dir=tmp_path,
        )
        assert opt_pulley["best_design"]["display_fom"] > opt_pulley["initial_design"]["display_fom"]


def test_wdm_link_eye_thermal_locking_and_foundry_corners() -> None:
    assert len(WDM_SCENARIO_CATALOG) == 5

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. WDM Link: Nominal open eye vs +8 K Thermal Drift collapse vs PI TiN Heater Relocked recovery
        w_nom = simulate_wdm_microring_link(WDMLinkConfig(scenario="nominal", num_channels=4, data_rate_per_ch_gbps=25.0), export_csv_dir=tmp_path)
        w_drift = simulate_wdm_microring_link(WDMLinkConfig(scenario="thermal_drift", num_channels=4, data_rate_per_ch_gbps=25.0))
        w_relock = simulate_wdm_microring_link(WDMLinkConfig(scenario="heater_relocked", num_channels=4, data_rate_per_ch_gbps=25.0))
        w_pam4 = simulate_wdm_microring_link(WDMLinkConfig(scenario="nominal", modulation_format="pam4", num_channels=4, data_rate_per_ch_gbps=50.0))

        assert Path(w_nom["eye_csv_path"]).is_file()
        assert w_nom["metrics"]["Q_factor"] > 5.0 and w_nom["metrics"]["link_open_pass"] is True
        assert w_drift["metrics"]["Q_factor"] < 0.65 * w_nom["metrics"]["Q_factor"]
        assert w_relock["metrics"]["Q_factor"] > 1.35 * w_drift["metrics"]["Q_factor"]
        assert w_relock["metrics"]["heater_lock_power_per_ch_mW"] > 0.5
        assert abs(w_relock["metrics"]["residual_detuning_error_pm"]) < abs(w_drift["metrics"]["residual_detuning_error_pm"]) * 0.15
        assert w_pam4["metrics"]["aggregate_bandwidth_Gbps"] == 200.0 and w_pam4["metrics"]["baud_rate_GBaud"] == 25.0

        # 2. Foundry Process Corners (Nominal / SS / FF / SF / FS) + Wafer Monte-Carlo Yield
        crn = run_foundry_process_corners(
            MRRDesignConfig(topology="point_circular_ap", core_material="Si", film_height_um=0.22, slab_height_um=0.09, ring_radius_um=12.0, gap_thru_um=0.21),
            pdk_key="gsip_soi220",
            mc_trials=120,
        )
        assert [c["corner"] for c in crn["corners"]] == ["Nominal", "SS", "FF", "SF", "FS"]
        assert crn["monte_carlo_summary"]["lambda_res_1sigma_pm"] > 10.0
        assert 0.0 <= crn["monte_carlo_summary"]["yield_ER_gt_10dB_pct"] <= 100.0

        # 3. Copilot NL Triggers + ASGI HTTP Endpoints + Token-Minimal MCP Tools (< 620 chars)
        c_pdk = process_chat_turn(create_initial_session(lang="en"), "Build PN + TiN heater ring with DRC and 3D LVS in GSIP", gds_export_dir=tmp_path)
        assert c_pdk["ui_view"] == "foundry" and c_pdk["foundry_pdk_result"]["drc"]["drc_clean"] is True

        c_wdm = process_chat_turn(create_initial_session(lang="zh"), "仿真 4通道 25Gbps 微环 WDM 眼图 热重锁定", gds_export_dir=tmp_path, lang="zh")
        assert c_wdm["ui_view"] == "foundry" and c_wdm["wdm_result"]["config"]["scenario"] == "heater_relocked"

        async def _check_foundry_http() -> None:
            old_exp = srv.GDS_EXPORT_DIR
            srv.GDS_EXPORT_DIR = tmp_path / "srv_fnd"
            try:
                st0, b0 = await _asgi_request("GET", "/")
                assert st0 == 200 and b"pill-foundry" in b0 and b"view-foundry" in b0

                st1, b1 = await _asgi_request("POST", "/api/pdk_drc_lvs", json_body={"pdk_key": "gsip_soi220", "ring_radius_um": 12.0, "run_cutline_fem": False})
                d1 = json.loads(b1)
                assert st1 == 200 and d1["drc"]["drc_clean"] is True and "lyrdb_download_url" in d1

                st2, b2 = await _asgi_request("POST", "/api/prism_optimize", json_body={"mode": "closure_audit"})
                assert st2 == 200 and json.loads(b2)["closure_pass"] is True

                st3, b3 = await _asgi_request("POST", "/api/wdm_link", json_body={"scenario": "nominal", "num_channels": 4})
                d3 = json.loads(b3)
                assert st3 == 200 and d3["metrics"]["Q_factor"] > 5.0 and "eye_csv_download_url" in d3

                st4, b4 = await _asgi_request("POST", "/api/process_corners", json_body={"pdk_key": "cornerstone_soi220", "mc_trials": 64})
                assert st4 == 200 and len(json.loads(b4)["corners"]) == 5
            finally:
                srv.GDS_EXPORT_DIR = old_exp

        asyncio.run(_check_foundry_http())

        for tool_name, args in [
            ("microring_pdk_drc", {"mode": "build_pn_heater_ring", "pdk": "gsip_soi220", "run_cutline": True}),
            ("microring_prism_optimize", {"mode": "closure_audit"}),
            ("microring_wdm_link", {"scenario": "heater_relocked", "n_ch": 4, "rate_gbps": 25.0}),
        ]:
            mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 201, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
            assert mcp_r is not None and not mcp_r["result"]["isError"]
            txt = mcp_r["result"]["content"][0]["text"]
            assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"

        f_crn = agent_fab_tolerance({"mode": "foundry_corners", "pdk": "gsip_soi220", "mc_trials": 64})
        assert len(json.dumps(f_crn)) < 620 and "yield_ER15_pct" in f_crn


def test_nonlinear_lle_fwm_shg_bistability_and_scattering() -> None:
    from microring import (
        FWMBSConfig,
        LLEConfig,
        SHGConfig,
        ThermalKerrBistabilityConfig,
        agent_nonlinear_lle,
        compute_resonator_dispersion_and_nl,
        simulate_chi2_shg_resonator,
        simulate_fwm_bragg_scattering,
        simulate_lle_microcomb,
        simulate_thermal_kerr_bistability,
    )

    # 1. Broadband 2D curved-FEM D_int(mu) + vector gamma_NL + analytical DKS + causal Raman red-shift
    cfg_sin = LLEConfig(
        core_material="Si3N4",
        film_height_um=0.80,
        ring_width_um=1.60,
        ring_radius_um=23.0,
        gap_thru_um=0.45,
        q_int_override=1.5e6,
        q_ext_override=1.5e6,
        pump_power_mw=80.0,
        detuning_end_kappa=17.0,
        mode="single_soliton",
        num_comb_modes=256,
        num_steps=2500,
    )
    disp = compute_resonator_dispersion_and_nl(cfg_sin)
    dm = disp["metrics"]
    assert dm["dispersion_regime"] == "anomalous" and dm["D2_2pi_kHz"] > 5000.0
    assert 0.5 < dm["gamma_NL_per_W_m"] < 2.5 and 0.5 < dm["P_th_OPO_mW"] < 15.0

    r_dks = simulate_lle_microcomb(cfg_sin, disp_cache=disp)
    md = r_dks["metrics"]
    assert md["comb_state"] == "dissipative_kerr_soliton"
    # Verify numerical SSFM soliton peak power & FWHM agree with exact analytical DKS laws within 6%
    assert abs(md["soliton_peak_power_W"] - md["analytic_soliton_peak_W"]) / md["analytic_soliton_peak_W"] < 0.06
    assert abs(md["pulse_fwhm_fs"] - md["analytic_pulse_fwhm_fs"]) / md["analytic_pulse_fwhm_fs"] < 0.08
    assert md["peak_to_bg_ratio"] > 50.0 and md["comb_3db_bandwidth_THz"] > 2.5

    # Causal Raman self-frequency shift must shift soliton centroid strictly toward RED (mu < 0, THz < 0)
    r_ram = simulate_lle_microcomb(LLEConfig(**{**asdict(cfg_sin), "include_raman": True}), disp_cache=disp)
    assert r_ram["metrics"]["comb_state"] == "dissipative_kerr_soliton"
    assert r_ram["metrics"]["spectral_centroid_mu"] < -0.2 and r_ram["metrics"]["raman_shift_THz"] < -0.1

    # Silicon 1550 nm TPA + free-carrier generation vs Mid-IR 2600 nm TPA-free cutoff
    r_si_tpa = simulate_lle_microcomb(LLEConfig(
        core_material="Si", film_height_um=0.22, ring_width_um=0.55, ring_radius_um=15.0,
        wavelength_nm=1550.0, q_int_override=1e5, q_ext_override=1e5, pump_power_mw=40.0,
        detuning_end_kappa=6.0, mode="single_soliton", include_tpa_fca=True,
        num_comb_modes=128, num_steps=1000, include_coupler_dispersion=False,
    ))
    assert r_si_tpa["metrics"]["final_free_carrier_cm3"] > 1e15

    # 2. Cross-band 4H-SiC Four-Wave Mixing Bragg Scattering (FWM-BS / QFC)
    r_fwm = simulate_fwm_bragg_scattering(FWMBSConfig(
        core_material="4H-SiC", film_height_um=0.50, ring_width_um=1.15, ring_radius_um=35.0,
        pump1_wl_nm=1550.0, pump2_wl_nm=1510.0, signal_wl_nm=750.0, pump1_power_mw=20.0, pump2_power_mw=20.0,
    ))
    mf = r_fwm["metrics"]
    assert 5.0 < mf["gamma_BS_per_W_m"] < 60.0 and mf["cooperativity_C_BS"] > 0.2
    assert mf["conversion_eff_phase_matched_pct"] > 10.0 and mf["spurious_suppression_dB"] > 5.0

    # 3. X-cut TFLN Chi(2) SHG with exact 2D vector overlap & pump depletion
    r_shg = simulate_chi2_shg_resonator(SHGConfig(
        core_material="LN_Xcut", film_height_um=0.60, slab_height_um=0.30, ring_width_um=1.40,
        ring_radius_um=50.0, fundamental_wl_nm=1550.0, q_int_fh=1e6, q_ext_fh=1e6, q_int_sh=5e5, q_ext_sh=5e5,
    ))
    ms = r_shg["metrics"]
    assert 2.0 < ms["QPM_period_um"] < 10.0 and ms["g2_2pi_MHz"] > 0.1 and ms["eta_SHG_undepleted_pct_per_W"] > 1e4
    assert r_shg["power_curve"][-1]["P_SH_mW"] > r_shg["power_curve"][0]["P_SH_mW"]
    assert r_shg["power_curve"][-1]["abs_efficiency_pct"] < 100.0

    # 4. High-power Photothermal + Kerr Bistability (Shark-Fin Broadening & Hysteresis)
    r_bis = simulate_thermal_kerr_bistability(ThermalKerrBistabilityConfig(
        core_material="Si3N4", ring_radius_um=40.0, q_int=1e6, q_ext=1e6, input_power_mw=25.0,
    ))
    mb = r_bis["metrics"]
    assert mb["is_bistable"] is True and mb["thermal_broadening_factor"] > 1.3 and mb["scan_hysteresis_GHz"] > 0.05

    # 5. Payne-Lacey Sidewall Roughness Scattering + Broadband Coupler Dispersion kappa(lambda)
    r_scat = simulate_mrr_topology(MRRDesignConfig(
        core_material="Si", film_height_um=0.22, ring_width_um=0.45, bus_width_um=0.45,
        ring_radius_um=15.0, gap_thru_um=0.18, alpha_loss_db_per_cm=0.2,
        sidewall_rms_roughness_nm=2.0, sidewall_corr_length_nm=50.0, span_nm=4.0,
    ))
    assert 0.8 < r_scat["metrics"]["alpha_scattering_db_per_cm"] < 3.5
    assert 500.0 < r_scat["metrics"]["backscatter_split_rms_mhz"] < 8000.0

    r_bb = simulate_mrr_topology(MRRDesignConfig(
        core_material="Si3N4", film_height_um=0.40, ring_width_um=1.00, bus_width_um=1.00,
        ring_radius_um=30.0, gap_thru_um=0.25, span_nm=100.0, num_spectrum_points=400,
        broadband_coupler_dispersion=True,
    ))
    assert r_bb["metrics"]["broadband_coupler_dispersive"] is True

    # 6. HTTP ASGI /api/nonlinear_lle & Token-Minimal MCP tool (<620 chars)
    async def _check_nl_http() -> None:
        st, body = await _asgi_request("POST", "/api/nonlinear_lle", json_body={
            "analysis": "bistability", "core_material": "Si3N4", "ring_radius_um": 40.0, "input_power_mw": 25.0,
        })
        d = json.loads(body)
        assert st == 200 and d["metrics"]["is_bistable"] is True

    asyncio.run(_check_nl_http())

    mcp_nl = handle_mcp_request({
        "jsonrpc": "2.0", "id": 301, "method": "tools/call",
        "params": {"name": "microring_nonlinear_lle", "arguments": {"analysis": "dispersion", "mat": "Si3N4", "h_um": 0.80, "w_ring_um": 1.60, "r_um": 23.0}},
    })
    assert mcp_nl is not None and not mcp_nl["result"]["isError"]
    txt = mcp_nl["result"]["content"][0]["text"]
    assert len(txt) < 620 and "D2_kHz" in txt
    ag_b = agent_nonlinear_lle({"analysis": "bistability", "mat": "Si3N4", "r_um": 40.0, "p_mw": 25.0})
    assert ag_b["bistable"] is True


def test_advanced_mrr_crow_euler_sensor_tdcmt_mzi_molecule() -> None:
    from microring import (
        EulerBendConfig,
        HighOrderFilterConfig,
        LargeSignalTDCMTConfig,
        MZICoupledMRRConfig,
        PhotonicMoleculeConfig,
        SensorAthermalConfig,
        agent_advanced_mrr,
        design_euler_racetrack_bend,
        simulate_high_order_mrr_filter,
        simulate_large_signal_td_cmt_modulator,
        simulate_mrr_sensor_and_athermal,
        simulate_mzi_coupled_mrr,
        simulate_photonic_molecule,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. High-order CROW-4 Chebyshev & SCISSOR-4 exact 4-entry unitary Redheffer cascade
        crow = simulate_high_order_mrr_filter(HighOrderFilterConfig(
            architecture="crow", prototype="chebyshev", order_n=4, target_bw_ghz=40.0,
        ))
        assert 30.0 < crow["metrics"]["bw_3dB_GHz"] < 50.0
        assert crow["metrics"]["oob_rejection_dB"] > 45.0
        assert crow["metrics"]["max_unitarity_sum"] <= 1.0005

        scis = simulate_high_order_mrr_filter(HighOrderFilterConfig(
            architecture="scissor", prototype="butterworth", order_n=4, target_bw_ghz=40.0,
        ))
        assert scis["metrics"]["max_unitarity_sum"] <= 1.0005 and scis["metrics"]["drop_IL_dB"] < 0.5

        # 2. Euler clothoid bend junction mismatch reduction + GDS export
        eul_gds = tmp_path / "euler_racetrack.gds"
        eul = design_euler_racetrack_bend(EulerBendConfig(
            core_material="Si", effective_radius_um=3.5, euler_fraction_p=0.5, export_gds_path=str(eul_gds),
        ))
        assert eul["metrics"]["euler_junction_mismatch_dB"] < eul["metrics"]["circular_junction_mismatch_dB"]
        assert eul_gds.is_file()

        # 3. Aqueous biosensor + TiO2 negative-dn/dT athermal synthesis
        sens = simulate_mrr_sensor_and_athermal(SensorAthermalConfig(
            core_material="Si", analyte_medium="water", film_height_um=0.22, ring_width_um=0.45, compute_athermal=True,
        ))
        assert 45.0 < sens["metrics"]["S_bulk_nm_per_RIU"] < 120.0
        assert sens["metrics"]["S_surface_pm_per_nm"] > 20.0
        assert sens["athermal"] is not None

        # 4. Large-signal TD-CMT modulator (detuning chirp vs chirp-free coupling modulation)
        td_det = simulate_large_signal_td_cmt_modulator(LargeSignalTDCMTConfig(modulation_type="detuning", bitrate_gbps=50.0))
        td_cpl = simulate_large_signal_td_cmt_modulator(LargeSignalTDCMTConfig(modulation_type="coupling", bitrate_gbps=50.0))
        assert td_det["metrics"]["dynamic_ER_dB"] > 3.0 and td_det["metrics"]["peak_transient_chirp_GHz"] > 0.2
        assert td_cpl["metrics"]["dynamic_ER_dB"] > 8.0 and td_cpl["metrics"]["effective_chirp_alpha_H"] == 0.0

        # 5. MZI-coupled tunable-kappa MRR
        mz_r = simulate_mzi_coupled_mrr(MZICoupledMRRConfig(core_material="Si", ring_radius_um=25.0))
        assert mz_r["metrics"]["max_Q_loaded"] > 5.0 * mz_r["metrics"]["min_Q_loaded"]

        # 6. Dual-ring photonic molecule & PT Exceptional Point sqrt sensitivity
        mol = simulate_photonic_molecule(PhotonicMoleculeConfig(mode="pt_ep", coupling_j_ghz=5.0, gamma1_ghz=0.5, gamma2_ghz=20.5))
        assert abs(mol["metrics"]["EP_vs_DP_sensitivity_gain_at_1e-3J"] - 2.0 / np.sqrt(1e-3)) < 1.0

        ag_adv = agent_advanced_mrr({"analysis": "crow", "order_n": 4, "bw_ghz": 40.0})
        assert len(json.dumps(ag_adv)) < 620


def test_quantum_sfwm_and_active_mrr_laser() -> None:
    from microring import (
        MRRLaserConfig,
        QuantumSFWMConfig,
        simulate_mrr_laser,
        simulate_quantum_sfwm_mrr,
    )

    # 1. Single-Q (< 0.92 ceiling) vs Dual-Q (> 0.95) Vernon JSA Schmidt purity & CAR / squeezing
    q_single = simulate_quantum_sfwm_mrr(QuantumSFWMConfig(
        core_material="Si", q_int=1.5e5, q_ext_pump=1.0e5, q_ext_si=1.0e5, pump_power_mw=0.5,
    ))
    q_dual = simulate_quantum_sfwm_mrr(QuantumSFWMConfig(
        core_material="Si", q_int=1.5e5, q_ext_pump=2.5e4, q_ext_si=1.5e5, pump_power_mw=0.5,
    ))
    assert q_single["metrics"]["pair_rate_MHz"] > 1.0 and q_single["metrics"]["CAR"] > 5.0
    assert q_single["metrics"]["JSA_spectral_purity"] < 0.92
    assert q_dual["metrics"]["JSA_spectral_purity"] > 0.95
    assert q_single["metrics"]["squeezing_at_P_onchip_dB"] > 0.5

    # 2. Rare-earth Er:TFLN & Heterogeneous InGaAsP MQW active microring lasers
    l_er = simulate_mrr_laser(MRRLaserConfig(gain_medium="Er_TFLN", ring_radius_um=50.0, operating_pump=5.0))
    l_mqw = simulate_mrr_laser(MRRLaserConfig(gain_medium="InGaAsP_MQW", ring_radius_um=20.0, operating_pump=10.0))
    assert l_er["metrics"]["threshold_value"] > 0.0 and l_er["metrics"]["operating_output_power_mW"] > 0.1
    assert l_er["metrics"]["intrinsic_linewidth_Hz"] < 5000.0
    assert l_mqw["metrics"]["threshold_value"] > 0.2 and l_mqw["metrics"]["relaxation_osc_f_RO_GHz"] > 5.0


def test_swg_phcr_and_piezo_saw_sbs() -> None:
    from microring import (
        PhCMicroringConfig,
        SAWAcoustoOpticConfig,
        SBSBrillouinConfig,
        SWGMicroringConfig,
        agent_saw_sbs,
        agent_swg_phc,
        simulate_phc_microring,
        simulate_saw_acousto_optic_mrr,
        simulate_sbs_brillouin_mrr,
        simulate_swg_microring,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. SWG aqueous biosensor ring (2nd-order Rytov EMT + Bloch + pillared GDS)
        swg_gds = tmp_path / "swg_ring.gds"
        swg = simulate_swg_microring(SWGMicroringConfig(
            core_material="Si", top_clad_material="Custom", custom_top_clad_n=1.318,
            film_height_um=0.22, ring_width_um=0.50, swg_period_nm=220.0, duty_cycle=0.50,
            export_gds_path=str(swg_gds),
        ))
        assert 1.45 < swg["metrics"]["neff_swg"] < 1.75
        assert 350.0 < swg["metrics"]["S_bulk_nm_per_RIU"] < 580.0
        assert swg["metrics"]["in_subwavelength_regime"] is True and swg_gds.is_file()

        # 2. PhCR selective mode splitting (NIST Si3N4 inner-wall corrugation + GDS)
        phc_gds = tmp_path / "phcr_ring.gds"
        phc = simulate_phc_microring(PhCMicroringConfig(
            core_material="Si3N4", film_height_um=0.50, ring_width_um=1.20, ring_radius_um=25.0,
            modulation_amplitude_nm=40.0, export_gds_path=str(phc_gds),
        ))
        assert 35.0 < phc["metrics"]["selective_mode_split_GHz"] < 85.0 and phc_gds.is_file()

        # 3. Piezoelectric SAW (AlN/SiO2/Si) & Suspended X-cut TFLN Lamb S0 (v_open > v_short, K_eff^2 > 0)
        saw_aln = simulate_saw_acousto_optic_mrr(SAWAcoustoOpticConfig(
            waveguide_material="AlN", box_material="SiO2", substrate_material="Si",
            film_height_um=0.50, box_thickness_um=1.00, idt_period_um=2.00,
        ))
        saw_ln = simulate_saw_acousto_optic_mrr(SAWAcoustoOpticConfig(
            waveguide_material="LN_Xcut", box_material="Air", substrate_material="Air",
            film_height_um=0.40, box_thickness_um=0.0, idt_period_um=2.00, acoustic_mode="lamb_s0",
        ))
        assert 3500.0 < saw_aln["metrics"]["v_open_m_per_s"] < 4700.0
        assert saw_aln["metrics"]["v_open_m_per_s"] > saw_aln["metrics"]["v_short_m_per_s"]
        assert 0.2 < saw_aln["metrics"]["K_eff_sq_pct"] < 2.0
        assert 6000.0 < saw_ln["metrics"]["v_open_m_per_s"] < 7400.0 and saw_ln["metrics"]["K_eff_sq_pct"] > 0.8

        # 4. Full 2D Solid-Mechanics FEM SBS (Forward & Backward suspended Si)
        sbs_f = simulate_sbs_brillouin_mrr(SBSBrillouinConfig(core_material="Si", clad_material="Air", sbs_direction="forward"))
        sbs_b = simulate_sbs_brillouin_mrr(SBSBrillouinConfig(core_material="Si", clad_material="Air", sbs_direction="backward"))
        assert 7.5 < sbs_f["metrics"]["Omega_B_2pi_GHz"] < 9.5 and sbs_f["metrics"]["G_B_per_W_m"] > 5000.0
        assert 15.0 < sbs_b["metrics"]["Omega_B_2pi_GHz"] < 18.5 and sbs_b["metrics"]["G_B_per_W_m"] > 100.0

        assert len(json.dumps(agent_swg_phc({"analysis": "swg"}))) < 620
        assert len(json.dumps(agent_saw_sbs({"analysis": "saw"}))) < 620


def test_nanoantenna_tcmt_and_frontier_stage12_integration() -> None:
    from microring import (
        NanoantennaTCMTConfig,
        TwoDMaterialMRRConfig,
        agent_2d_material_mrr,
        agent_nanoantenna_tcmt,
        fit_nanoantenna_tcmt_spectrum,
        simulate_2d_material_mrr,
        simulate_nanoantenna_tcmt,
    )

    # 1. Exact Suh-Wang-Fan energy conservation across MIM, Fano/qBIC, SEIRA & EP regimes
    mim = simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(regime="mim_absorber", num_ports=1))
    fano = simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(regime="fano_eit_qbic", num_ports=2))
    seira = simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(regime="seira_molecular", num_ports=1, analyte_preset="PMMA"))
    ep = simulate_nanoantenna_tcmt(NanoantennaTCMTConfig(regime="metasurface_ep", num_ports=2))
    assert abs(mim["metrics"]["peak_absorption_pct"] - 100.0) < 1e-4 and mim["metrics"]["max_energy_conservation_err"] < 1e-12
    assert fano["metrics"]["max_energy_conservation_err"] < 1e-12
    assert seira["metrics"]["peak_SEIRA_diff_signal_pct"] > 1.0 and ep["metrics"]["max_energy_conservation_err"] < 1e-12

    # 2. Blind 6-parameter SEIRA inverse fit recovery (R^2 > 0.999)
    nu = np.asarray(seira["spectrum"]["wavenumber_cm1"])
    r_sig = np.asarray(seira["spectrum"]["R"])
    fit = fit_nanoantenna_tcmt_spectrum(nu, r_sig, with_molecule=True, nu_mol_guess_cm1=1725.0)
    assert fit["metrics"]["r_squared"] > 0.999 and abs(fit["metrics"]["nu0_molecule_cm1"] - 1730.0) < 1.5

    # 2b. Expanded 27-Material 2D vdW Library on MRR (Graphene SLG/DLG/BLG, TMDs, Bulk vdW, Biaxial a-MoO3, MXene, Weyl WTe2, Ferroelectric/chi2)
    from microring import TWOD_MATERIAL_CATALOG, evaluate_2d_material_tensor, list_2d_materials
    assert len(TWOD_MATERIAL_CATALOG) == 27 and len(list_2d_materials()) == 27
    gr = simulate_2d_material_mrr(TwoDMaterialMRRConfig(material_2d="Graphene", capacitor_type="SLG"))
    ws2 = simulate_2d_material_mrr(TwoDMaterialMRRConfig(material_2d="WS2", v_gate_sweep_v=(0.0, 3.0, 6.0)))
    hbn = simulate_2d_material_mrr(TwoDMaterialMRRConfig(
        material_2d="hBN", core_material="Ge", clad_material="CaF2", top_clad_material="Air",
        film_height_um=1.2, ring_width_um=2.0, ring_radius_um=60.0, wavelength_nm=6800.0, v_gate_sweep_v=(0.0,),
    ))
    moo3_0 = simulate_2d_material_mrr(TwoDMaterialMRRConfig(
        material_2d="alpha_MoO3", core_material="Ge", clad_material="CaF2", top_clad_material="Air",
        film_height_um=1.8, ring_width_um=3.2, ring_radius_um=90.0, wavelength_nm=10800.0,
        crystal_angle_deg=0.0, v_gate_sweep_v=(0.0,),
    ))
    moo3_90 = simulate_2d_material_mrr(TwoDMaterialMRRConfig(
        material_2d="alpha_MoO3", core_material="Ge", clad_material="CaF2", top_clad_material="Air",
        film_height_um=1.8, ring_width_um=3.2, ring_radius_um=90.0, wavelength_nm=10800.0,
        crystal_angle_deg=90.0, v_gate_sweep_v=(0.0,),
    ))
    wte2_t = evaluate_2d_material_tensor("WTe2", 12000.0)
    mx_t = evaluate_2d_material_tensor("Ti3C2Tx_MXene", 1550.0)
    blg_t = evaluate_2d_material_tensor("Bilayer_Graphene", 3200.0, v_gate_v=5.0)
    fe_r = simulate_2d_material_mrr(TwoDMaterialMRRConfig(material_2d="In2Se3_alpha", v_gate_sweep_v=(0.0, 2.0, 5.0)))
    assert 600.0 < gr["metrics"]["alpha_2d_max_dB_per_cm"] < 950.0
    assert gr["metrics"]["alpha_2d_min_dB_per_cm"] < 80.0 and gr["metrics"]["MRR_dynamic_ER_dB"] > 2.0
    assert ws2["metrics"]["phase_to_loss_ratio_dn_dk"] > 20.0
    assert hbn["metrics"]["hbn_dispersion_regime"] == "Hyperbolic_Type_II_Reststrahlen"
    assert moo3_0["metrics"]["dispersion_regime"] == "InPlane_Hyperbolic_Biaxial"
    # High-index Ge waveguide longitudinal E_z makes 90 deg weaker negative (-4.6e-4) vs 0 deg (-1.56e-3), verified 1.3-2.1% vs COMSOL 6.4!
    assert moo3_0["metrics"]["delta_neff_V0"] < moo3_90["metrics"]["delta_neff_V0"] < 0.0
    assert abs(moo3_0["metrics"]["delta_neff_V0"]) > 3.0 * abs(moo3_90["metrics"]["delta_neff_V0"])
    assert wte2_t["dispersion_regime"] == "InPlane_Hyperbolic_Plasmonic"
    assert mx_t["eps_u"].real < 0.0 and blg_t["bandgap_eV"] > 0.15
    assert fe_r["metrics"]["dispersion_regime"] == "Ferroelectric_NonVolatile_EO" and fe_r["metrics"]["max_resonance_shift_pm"] > 50.0
    assert len(json.dumps(agent_2d_material_mrr({"material_2d": "Graphene"}))) < 620
    assert agent_2d_material_mrr({"list_materials": True})["count"] == 27

    # 3. Stage 12 HTTP ASGI /api/frontier_physics + UI pill-frontier + Copilot EN/ZH + MCP tools #17-#21
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate Mid-IR nanoantenna SEIRA TCMT", gds_export_dir=tmp_path)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "nanoantenna_tcmt"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "仿真石墨烯微环调制器", gds_export_dir=tmp_path, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "twod_material"

        async def _check_frontier_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"pill-frontier" in b0 and b"view-frontier" in b0
            for payload in (
                {"analysis": "nanoantenna_tcmt", "regime": "seira_molecular"},
                {"analysis": "twod_material", "material_2d": "Graphene"},
                {"analysis": "swg", "swg_period_nm": 220.0},
                {"analysis": "saw", "waveguide_material": "AlN", "idt_period_um": 2.0},
                {"analysis": "crow", "order_n": 4, "target_bw_ghz": 40.0},
            ):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body=payload)
                assert st == 200 and "metrics" in json.loads(body)

        asyncio.run(_check_frontier_http())

    for tool_name, args in [
        ("microring_advanced_mrr", {"analysis": "crow", "order_n": 4}),
        ("microring_swg_phc", {"analysis": "phcr", "amp_nm": 40.0}),
        ("microring_saw_sbs", {"analysis": "sbs", "direction": "forward"}),
        ("microring_nanoantenna_tcmt", {"regime": "seira_molecular", "analyte": "PMMA"}),
        ("microring_2d_material_mrr", {"material_2d": "Graphene", "capacitor_type": "SLG"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 401, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"

    assert len(json.dumps(agent_nanoantenna_tcmt({"regime": "mim_absorber"}))) < 620


def test_photodetector_oeo_and_polarization_mdm() -> None:
    from microring import (
        OEONeuronConfig,
        PBSMDMConfig,
        PSRConfig,
        WaveguidePDConfig,
        simulate_oeo_neuron,
        simulate_pbs_or_mdm,
        simulate_psr_rotator,
        simulate_waveguide_photodetector,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        pd_gds = tp / "ge_pd.gds"
        pd_r = simulate_waveguide_photodetector(WaveguidePDConfig(export_gds_path=str(pd_gds)))
        assert 0.65 < pd_r["metrics"]["responsivity_A_per_W"] < 1.25
        assert pd_r["metrics"]["f_3dB_OE_GHz"] > 25.0 and pd_gds.is_file()

        oeo = simulate_oeo_neuron(OEONeuronConfig())
        assert oeo["metrics"]["optical_cascadable"] is True
        assert oeo["metrics"]["neuron_bandwidth_GHz"] > 0.5

        psr_gds = tp / "psr.gds"
        psr = simulate_psr_rotator(PSRConfig(export_gds_path=str(psr_gds)))
        assert 0.58 < psr["metrics"]["hybridization_width_um"] < 0.74
        assert psr["metrics"]["conversion_efficiency_pct"] > 95.0 and psr_gds.is_file()

        mdm_gds = tp / "mdm.gds"
        mdm = simulate_pbs_or_mdm(PBSMDMConfig(device_type="mdm_te1", export_gds_path=str(mdm_gds)))
        assert 0.80 < mdm["metrics"]["phase_matched_w_bus_um"] < 0.96
        assert mdm["metrics"]["insertion_loss_dB"] < 0.5 and mdm["metrics"]["crosstalk_or_PER_dB"] < -20.0
        assert mdm_gds.is_file()


def test_pcm_photonics_and_pnn_computing() -> None:
    from microring import (
        MRRWeightBankConfig,
        MZIMeshConfig,
        PCMMRRConfig,
        PCMThermalPulseConfig,
        simulate_mrr_weight_bank,
        simulate_mzi_unitary_mesh,
        simulate_pcm_mrr_switch,
        simulate_pcm_thermal_pulse,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        pcm_gds = tp / "sb2se3_mrr.gds"
        pcm = simulate_pcm_mrr_switch(PCMMRRConfig(pcm_material="Sb2Se3", num_levels=5, export_gds_path=str(pcm_gds)))
        assert 0.04 < pcm["metrics"]["delta_neff_a_to_c"] < 0.12
        assert pcm["metrics"]["modal_FOM_dn_over_dk"] > 100.0 and pcm_gds.is_file()

        pulse = simulate_pcm_thermal_pulse(PCMThermalPulseConfig(pcm_material="Sb2Se3"))
        assert pulse["metrics"]["RESET_amorphization_pass"] is True
        assert pulse["metrics"]["SET_crystallization_pass"] is True

        wb = simulate_mrr_weight_bank(MRRWeightBankConfig(num_rows=4, num_cols=4))
        assert wb["metrics"]["ENOB_bits_precompensated"] > wb["metrics"]["ENOB_bits_uncompensated"] + 4.0

        mesh_gds = tp / "clements_6x6.gds"
        clem = simulate_mzi_unitary_mesh(MZIMeshConfig(mesh_size_n=6, architecture="clements", export_gds_path=str(mesh_gds)))
        reck = simulate_mzi_unitary_mesh(MZIMeshConfig(mesh_size_n=6, architecture="reck"))
        assert clem["metrics"]["ideal_decomposition_fro_err"] < 1e-12
        assert reck["metrics"]["ideal_decomposition_fro_err"] < 1e-12
        assert clem["metrics"]["mean_unitary_fidelity"] > 0.98 and mesh_gds.is_file()


def test_wbg_awg_and_pic_circuit_netlist() -> None:
    from microring import (
        AWGConfig,
        PICNetlistConfig,
        WaveguideBraggConfig,
        simulate_awg_demux,
        simulate_pic_circuit_netlist,
        simulate_waveguide_bragg_grating,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        wbg_gds = tp / "wbg_pi.gds"
        wbg = simulate_waveguide_bragg_grating(WaveguideBraggConfig(grating_type="pi_phase_shifted", export_gds_path=str(wbg_gds)))
        assert wbg["metrics"]["peak_reflectivity_pct"] > 90.0
        assert wbg["metrics"]["pi_defect_peak_T"] > 0.85 and wbg["metrics"]["pi_defect_Q"] > 500.0
        assert wbg_gds.is_file()

        awg_gds = tp / "awg_8ch.gds"
        awg = simulate_awg_demux(AWGConfig(num_channels=8, export_gds_path=str(awg_gds)))
        assert awg["metrics"]["adjacent_crosstalk_dB"] < -18.0 and awg["metrics"]["center_channel_IL_dB"] < 3.0
        assert awg_gds.is_file()

        snp_p = tp / "ramzi.s4p"
        for preset in ("ramzi_linearized", "mzi_filter", "wbg_fabry_perot", "dual_ring_vernier"):
            net = simulate_pic_circuit_netlist(PICNetlistConfig(preset=preset, export_snp_path=str(snp_p) if preset == "ramzi_linearized" else None))
            assert net["metrics"]["passivity_verified"] is True and net["metrics"]["max_extinction_ratio_dB"] > 5.0
        assert snp_p.is_file()


def test_adjoint_inverse_design_and_v311_fullstack_integration() -> None:
    from microring import (
        AdjointInverseConfig,
        optimize_inverse_photonic_device,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        inv_gds = tp / "inv_y.gds"
        inv = optimize_inverse_photonic_device(AdjointInverseConfig(max_iterations=24, export_gds_path=str(inv_gds)))
        assert inv["metrics"]["optimized_transmission_pct"] > 92.0
        assert inv["metrics"]["optimized_IL_dB"] < 0.35
        assert inv["metrics"]["IL_improvement_dB"] > 1.0 and inv_gds.is_file()

        # Bilingual Copilot EN + ZH triggers for new v3.11.0 engines
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate Ge-on-Si waveguide photodetector", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "waveguide_pd"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "仿真 Clements 幺正网格", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "mzi_mesh"

        async def _check_v311_http() -> None:
            for payload in (
                {"analysis": "oeo_neuron"},
                {"analysis": "mrr_weight_bank", "num_rows": 4, "num_cols": 4},
                {"analysis": "pic_netlist", "preset": "mzi_filter"},
                {"analysis": "wbg", "grating_type": "uniform", "num_periods": 60},
            ):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body=payload)
                assert st == 200 and "metrics" in json.loads(body)

        asyncio.run(_check_v311_http())

    for tool_name, args in [
        ("microring_photodetector", {"analysis": "oeo_neuron"}),
        ("microring_polarization_mdm", {"analysis": "pbs_dc"}),
        ("microring_pcm_photonics", {"analysis": "pcm_pulse", "pcm_material": "Sb2Se3"}),
        ("microring_photonic_computing", {"analysis": "clements", "mesh_size_n": 4}),
        ("microring_wbg_awg", {"analysis": "wbg", "grating_type": "uniform", "num_periods": 60}),
        ("microring_pic_netlist", {"preset": "mzi_filter"}),
        ("microring_inverse_adjoint", {"max_iterations": 10}),
        ("microring_mrr_ep", {"regime": "exceptional_surface"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 501, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_mrr_exceptional_point_suite_and_petermann_audit() -> None:
    from microring import (
        EP_REGIME_CATALOG,
        MRRExceptionalPointConfig,
        simulate_mrr_exceptional_point,
    )

    assert len(EP_REGIME_CATALOG) == 5
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        chiral = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="chiral_single_ring", export_gds_path=str(tp / "chiral.gds")))
        assert abs(chiral["metrics"]["fitted_power_law_exponent"] - 0.5) < 0.02
        assert chiral["metrics"]["reflection_asymmetry_dB"] > 80.0 and (tp / "chiral.gds").is_file()

        es = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="exceptional_surface", export_gds_path=str(tp / "es.gds")))
        assert es["metrics"]["fab_drift_immune_ES"] is True and es["metrics"]["max_R_bwd_on_ES"] < 1e-6 and (tp / "es.gds").is_file()

        ep3 = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="pt_ep_n", order_n=3, synthesize_fem_gap=True, export_gds_path=str(tp / "ep3.gds")))
        ep4 = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="pt_ep_n", order_n=4))
        assert abs(ep3["metrics"]["fitted_power_law_exponent"] - 1.0 / 3.0) < 0.02
        assert abs(ep4["metrics"]["fitted_power_law_exponent"] - 0.25) < 0.02
        assert 0.10 < ep3["metrics"]["synthesized_gap_EP_um"] < 0.65 and (tp / "ep3.gds").is_file()

        apt = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="anti_pt_bus"))
        assert apt["metrics"]["locked_freq_split_at_0p5_EP_GHz"] < 1e-4

        enc = simulate_mrr_exceptional_point(MRRExceptionalPointConfig(regime="ep_encircling"))
        assert enc["metrics"]["asymmetric_mode_switch_pass"] is True and enc["metrics"]["chiral_switching_contrast"] > 0.85

        # Copilot EN/ZH + HTTP /api/frontier_physics
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "仿真微环三阶奇异点 EP3", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "mrr_ep"
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate bus-mirror exceptional surface MRR", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "mrr_ep"

        async def _check_ep_http() -> None:
            st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": "mrr_ep", "regime": "pt_ep_n", "order_n": 3})
            assert st == 200 and json.loads(body)["metrics"]["order_N"] == 3

        asyncio.run(_check_ep_http())


def test_opa_lidar_and_slab_diffractive_live_physics() -> None:
    from microring import (
        OPALiDARConfig,
        SlabDiffractiveConfig,
        simulate_optical_phased_array,
        simulate_slab_diffractive_pic,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # Live parameter sensitivity: changing steering angle 15 -> -22 deg & N=16 -> 32 must recompute from first principles!
        opa1 = simulate_optical_phased_array(OPALiDARConfig(num_antennas=16, steer_theta_deg=15.0, export_gds_path=str(tp / "opa.gds")))
        opa2 = simulate_optical_phased_array(OPALiDARConfig(num_antennas=32, steer_theta_deg=-22.0))
        assert abs(opa1["metrics"]["steered_peak_theta_deg"] - 15.0) < 0.6
        assert abs(opa2["metrics"]["steered_peak_theta_deg"] - (-22.0)) < 0.6
        assert opa2["metrics"]["beam_FWHM_theta_deg"] < 0.7 * opa1["metrics"]["beam_FWHM_theta_deg"]
        assert opa1["metrics"]["SLSR_sidelobe_suppression_dB"] > 5.0 and (tp / "opa.gds").is_file()

        fpr = simulate_slab_diffractive_pic(SlabDiffractiveConfig(mode="rowland_fpr", export_gds_path=str(tp / "fpr.gds")))
        pddnn = simulate_slab_diffractive_pic(SlabDiffractiveConfig(mode="diffractive_pddnn", target_task="beam_router", export_gds_path=str(tp / "pddnn.gds")))
        assert 2.6 < fpr["metrics"]["n_slab_eff"] < 3.0 and (tp / "fpr.gds").is_file()
        assert pddnn["metrics"]["routing_or_unitary_fidelity"] > 0.90 and (tp / "pddnn.gds").is_file()


def test_eam_soa_and_single_pass_gnlse_ppln() -> None:
    from microring import (
        EAMConfig,
        GNLSEConfig,
        OpticalAmplifierConfig,
        PPLNQPMConfig,
        simulate_eam_modulator,
        simulate_gnlse_supercontinuum,
        simulate_optical_amplifier,
        simulate_ppln_qpm,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        eam_fke = simulate_eam_modulator(EAMConfig(eam_type="gesi_fke", wavelength_nm=1610.0, export_gds_path=str(tp / "eam.gds")))
        eam_fke_long = simulate_eam_modulator(EAMConfig(eam_type="gesi_fke", wavelength_nm=1610.0, eam_length_um=80.0))
        assert eam_fke["metrics"]["extinction_ratio_dB"] > 1.5 and eam_fke["metrics"]["f_3dB_RC_GHz"] > 50.0
        assert abs(eam_fke_long["metrics"]["extinction_ratio_dB"] - 2.0 * eam_fke["metrics"]["extinction_ratio_dB"]) < 0.05
        assert (tp / "eam.gds").is_file()

        soa = simulate_optical_amplifier(OpticalAmplifierConfig(amp_type="soa_ingaasp", export_gds_path=str(tp / "soa.gds")))
        edwa = simulate_optical_amplifier(OpticalAmplifierConfig(amp_type="edwa_si3n4", length_mm=100.0, pump_or_current_ma=250.0, internal_loss_db_per_cm=0.15, active_width_um=1.6, active_height_um=0.8, confinement_gamma=0.75))
        assert soa["metrics"]["small_signal_gain_G0_dB"] > 15.0 and soa["metrics"]["noise_figure_NF_dB"] < 10.0 and (tp / "soa.gds").is_file()
        assert edwa["metrics"]["small_signal_gain_G0_dB"] > 20.0 and edwa["metrics"]["noise_figure_NF_dB"] < 6.0

        gn = simulate_gnlse_supercontinuum(GNLSEConfig(num_grid_pts=512, num_steps=140))
        assert gn["metrics"]["dispersion_regime"] == "anomalous" and gn["metrics"]["SC_20dB_bandwidth_nm"] > 250.0

        ppln = simulate_ppln_qpm(PPLNQPMConfig(export_gds_path=str(tp / "ppln.gds")))
        assert 3.0 < ppln["metrics"]["QPM_poling_period_um"] < 5.0
        assert ppln["metrics"]["normalized_efficiency_pct_per_W_cm2"] > 2000.0 and (tp / "ppln.gds").is_file()


def test_crossings_router_isolator_mems_and_v312_fullstack() -> None:
    from microring import (
        AdiabaticTaperConfig,
        OpticalIsolatorConfig,
        PICAutoRouterConfig,
        PhotonicMEMSConfig,
        WaveguideCrossingConfig,
        route_pic_waveguides,
        simulate_adiabatic_taper,
        simulate_optical_isolator,
        simulate_photonic_mems_switch,
        simulate_waveguide_crossing,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        crs = simulate_waveguide_crossing(WaveguideCrossingConfig(export_gds_path=str(tp / "crs.gds")))
        assert crs["metrics"]["FDFD_insertion_loss_dB"] < 0.35 and crs["metrics"]["FDFD_adjacent_crosstalk_dB"] < -25.0 and (tp / "crs.gds").is_file()

        tap = simulate_adiabatic_taper(AdiabaticTaperConfig(export_gds_path=str(tp / "tap.gds")))
        assert tap["metrics"]["insertion_loss_dB"] < 0.05 and (tp / "tap.gds").is_file()

        rt = route_pic_waveguides(PICAutoRouterConfig(num_channels=4, reverse_port_order=True, export_gds_path=str(tp / "rt.gds")))
        assert rt["metrics"]["detected_waveguide_crossings"] == 6 and rt["metrics"]["max_path_length_mismatch_um"] < 1e-3 and (tp / "rt.gds").is_file()

        iso_mo = simulate_optical_isolator(OpticalIsolatorConfig(iso_type="magneto_optic_ceyig", export_gds_path=str(tp / "iso.gds")))
        iso_st = simulate_optical_isolator(OpticalIsolatorConfig(iso_type="spatiotemporal_eo"))
        assert iso_mo["metrics"]["NRPS_rad_per_cm"] > 20.0 and iso_mo["metrics"]["peak_isolation_dB"] > 25.0 and (tp / "iso.gds").is_file()
        assert iso_st["metrics"]["peak_isolation_dB"] > 25.0

        m_c = simulate_photonic_mems_switch(PhotonicMEMSConfig(beam_type="cantilever", export_gds_path=str(tp / "mems.gds")))
        m_b = simulate_photonic_mems_switch(PhotonicMEMSConfig(beam_type="doubly_clamped"))
        assert 2.0 < m_c["metrics"]["pull_in_voltage_V"] < 5.0 and (tp / "mems.gds").is_file()
        assert 6.0 < (m_b["metrics"]["mechanical_resonance_MHz"] / m_c["metrics"]["mechanical_resonance_MHz"]) < 6.8

        # Bilingual Copilot + HTTP /api/frontier_physics + MCP tools #30-#35 (< 620 chars)
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "仿真光学相控阵 LiDAR 扫描", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "opa_lidar"
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate photonic MEMS cantilever pull-in switch", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "photonic_mems"

        async def _check_v312_http() -> None:
            for payload in (
                {"analysis": "opa_lidar", "num_antennas": 12},
                {"analysis": "slab_diffractive", "mode": "rowland_fpr"},
                {"analysis": "optical_amplifier", "amp_type": "soa_ingaasp"},
                {"analysis": "isolator_mems", "sub_mode": "cantilever"},
            ):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body=payload)
                assert st == 200 and "metrics" in json.loads(body)

        asyncio.run(_check_v312_http())

    for tool_name, args in [
        ("microring_opa_lidar", {"num_antennas": 12, "steer_theta_deg": 10.0}),
        ("microring_slab_diffractive", {"mode": "rowland_fpr"}),
        ("microring_eam_soa", {"analysis": "soa"}),
        ("microring_gnlse_ppln", {"analysis": "ppln"}),
        ("microring_routing_crossings", {"analysis": "router", "num_channels": 4}),
        ("microring_isolator_mems", {"analysis": "isolator", "iso_type": "spatiotemporal_eo"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 601, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_eom_rf_packaging_eye_ber_tdecq_and_36mcp() -> None:
    from microring import (
        EOMRFLinkConfig,
        simulate_eom_eye_ber_link,
        simulate_eom_rf_packaging,
    )

    # 1. Exact live packaging hierarchy: Flip-Chip / GSG Probe >> 350 um Wirebond > 700 um Wirebond
    r_gsg = simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type="gsg_probe", baud_rate_gbaud=112.0, modulation_format="PAM4", ffe_taps=5))
    r_fc = simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type="flip_chip_bump", baud_rate_gbaud=112.0, modulation_format="PAM4", ffe_taps=5))
    r_wb350 = simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type="wirebond", wirebond_length_um=350.0, baud_rate_gbaud=112.0, modulation_format="PAM4", ffe_taps=5))
    r_wb700 = simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type="wirebond", wirebond_length_um=700.0, baud_rate_gbaud=112.0, modulation_format="PAM4", ffe_taps=5))
    r_nrz = simulate_eom_eye_ber_link(EOMRFLinkConfig(launch_type="gsg_probe", baud_rate_gbaud=100.0, modulation_format="NRZ", ffe_taps=0))

    assert r_gsg["metrics"]["f_3dBo_packaged_GHz"] > r_wb350["metrics"]["f_3dBo_packaged_GHz"] > r_wb700["metrics"]["f_3dBo_packaged_GHz"]
    assert r_fc["metrics"]["f_3dBo_packaged_GHz"] > r_wb350["metrics"]["f_3dBo_packaged_GHz"] + 25.0
    # 5-tap MMSE FFE must significantly reduce BER at 224 Gbps PAM4
    assert r_gsg["eye_metrics"]["eq_BER"] < 0.01 * r_gsg["eye_metrics"]["raw_BER"]
    assert r_gsg["eye_metrics"]["pass_kp4_fec"] and r_fc["eye_metrics"]["pass_kp4_fec"]
    assert r_gsg["eye_metrics"]["TDECQ_dB"] < 3.6 and r_fc["eye_metrics"]["TDECQ_dB"] < 3.4
    assert r_nrz["eye_metrics"]["pass_error_free"] and len(r_gsg["eye_diagram_eq"]["traces_mA"]) >= 20
    assert "# GHz S RI R" in r_gsg["rf_packaging"]["touchstone_s2p"]

    # On-chip distributed thin-film termination mode works cleanly
    r_tf = simulate_eom_rf_packaging(EOMRFLinkConfig(termination_mode="onchip_50ohm_tin", launch_type="flip_chip_bump", include_m2_bridge=True))
    assert r_tf["packaging_geometry"]["m2_bridge"]["enabled"] and r_tf["packaging_geometry"]["termination"]["mode"] == "onchip_50ohm_tin"

    # 2. Bilingual Copilot + HTTP /api/frontier_physics + MCP tool #36 (< 620 chars)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate 224G PAM4 TFLN EOM eye diagram and TDECQ with flip-chip bump", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "eom_rf_eye"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "分析金丝键合封装对调制器眼图和误码率的影响", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "eom_rf_eye"

    async def _check_v313_http() -> None:
        st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": "eom_rf_eye", "launch_type": "flip_chip_bump", "baud_rate_gbaud": 112.0})
        assert st == 200
        d = json.loads(body)
        assert "metrics" in d and "eye_diagram_eq" in d and d["metrics"]["launch_type"] == "flip_chip_bump"

    asyncio.run(_check_v313_http())

    mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 701, "method": "tools/call", "params": {"name": "microring_eom_rf_eye", "arguments": {"launch_type": "wirebond", "baud_rate_gbaud": 56.0, "modulation_format": "PAM4"}}})
    assert mcp_r is not None and not mcp_r["result"]["isError"]
    txt = mcp_r["result"]["content"][0]["text"]
    assert len(txt) < 620, f"MCP microring_eom_rf_eye too verbose ({len(txt)} chars): {txt}"


def test_all_10_mrr_applications_and_41mcp() -> None:
    from microring import (
        EOCombSFDConfig,
        MRRGyroscopeConfig,
        MRRMWPConfig,
        MRROAMEmitterConfig,
        MRROPOSSBConfig,
        MRROptomechConfig,
        MRRSensingSpecConfig,
        MRRSystemAppConfig,
        TopologicalMRRConfig,
        VernierSILLaserConfig,
        simulate_eo_comb_and_sfd,
        simulate_mrr_mwp_processor,
        simulate_mrr_nanoparticle_and_dcs,
        simulate_mrr_oam_emitter,
        simulate_mrr_opo_and_kerr_ssb,
        simulate_mrr_optical_gyroscope,
        simulate_mrr_optomechanics_transducer,
        simulate_mrr_reservoir_and_switch,
        simulate_topological_mrr_lattice,
        simulate_vernier_sil_laser,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. Vernier ECL + Self-Injection-Locked Laser (TRN) + RFOG Optical Gyroscope
        v_ecl = simulate_vernier_sil_laser(VernierSILLaserConfig(mode="vernier_ecl", export_gds_path=str(tp / "vernier.gds")))
        assert v_ecl["metrics"]["vernier_enhancement_M"] > 9.0 and v_ecl["metrics"]["estimated_SMSR_dB"] > 45.0
        assert Path(v_ecl["metrics"]["gds_path"]).is_file()
        v_sil = simulate_vernier_sil_laser(VernierSILLaserConfig(mode="self_injection_locked"))
        assert v_sil["metrics"]["SIL_stabilization_K"] > 100.0 and v_sil["metrics"]["SIL_intrinsic_linewidth_Hz"] < 5.0
        g_res = simulate_mrr_optical_gyroscope(MRRGyroscopeConfig(export_gds_path=str(tp / "rfog.gds")))
        assert g_res["metrics"]["sagnac_scale_factor_Hz_per_deg_s"] > 50.0 and g_res["metrics"]["shot_noise_ARW_deg_per_rt_h"] < 0.5
        assert Path(g_res["metrics"]["gds_path"]).is_file()

        # 2. MRR Microwave Photonics (TTD/OBFN, RF Notch, OEO, Optical Differentiator & Integrator)
        m_ttd = simulate_mrr_mwp_processor(MRRMWPConfig(mode="ttd_obfn", export_gds_path=str(tp / "ttd.gds")))
        assert m_ttd["metrics"]["mean_group_delay_ps"] > 200.0 and m_ttd["metrics"]["delay_bandwidth_product"] > 1.5
        assert Path(m_ttd["metrics"]["gds_path"]).is_file()
        m_nch = simulate_mrr_mwp_processor(MRRMWPConfig(mode="rf_notch_filter"))
        assert m_nch["metrics"]["notch_rejection_dB"] > 30.0
        m_oeo = simulate_mrr_mwp_processor(MRRMWPConfig(mode="oeo_oscillator"))
        assert m_oeo["metrics"]["phase_noise_10kHz_dBc_Hz"] < -95.0
        m_dif = simulate_mrr_mwp_processor(MRRMWPConfig(mode="temporal_calculus", calculus_op="differentiator"))
        m_int = simulate_mrr_mwp_processor(MRRMWPConfig(mode="temporal_calculus", calculus_op="integrator", pulse_fwhm_ps=15.0))
        assert m_dif["metrics"]["normalized_RMSE_pct"] < 10.0 and m_int["metrics"]["normalized_RMSE_pct"] < 5.0

        # 3. Resonant EO Frequency Comb (1R vs Coupled 2R >5x boost), SFD, Kerr SSB Isolator (>20 dB) & chi(3)/chi(2) OPO
        e_1r = simulate_eo_comb_and_sfd(EOCombSFDConfig(mode="single_ring_eocomb"))
        e_2r = simulate_eo_comb_and_sfd(EOCombSFDConfig(mode="coupled_ring_eocomb", export_gds_path=str(tp / "eocomb.gds")))
        assert e_2r["metrics"]["pump_to_comb_efficiency_pct"] > 5.0 * e_1r["metrics"]["pump_to_comb_efficiency_pct"]
        assert Path(e_2r["metrics"]["gds_path"]).is_file()
        e_sfd = simulate_eo_comb_and_sfd(EOCombSFDConfig(mode="synthetic_freq_dim"))
        assert e_sfd["metrics"]["band_chiral_asymmetry"] > 0.1
        o_ssb = simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="kerr_ssb_isolator"))
        assert o_ssb["metrics"]["symmetry_broken"] and o_ssb["metrics"]["passive_isolation_dB"] > 19.0
        o_c3 = simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="chi3_opo"))
        assert 0.2 < o_c3["metrics"]["OPO_threshold_mW"] < 15.0 and o_c3["metrics"]["conversion_efficiency_pct"] > 10.0
        o_c2 = simulate_mrr_opo_and_kerr_ssb(MRROPOSSBConfig(mode="chi2_dropo", core_material="LN_Xcut", wavelength_nm=775.0, film_height_um=0.60, slab_height_um=0.30, waveguide_width_um=1.20))
        assert o_c2["metrics"]["DROPO_threshold_uW"] < 10.0 and o_c2["metrics"]["g2_coupling_MHz"] > 0.5

        # 4. OAM Vortex Emitter (+GDS), Cavity Optomechanics (Ground-State Cooling), Quantum Transducer & Topological SSH/Hafezi
        oam = simulate_mrr_oam_emitter(MRROAMEmitterConfig(target_oam_charge_l=2, export_gds_path=str(tp / "oam.gds")))
        assert oam["metrics"]["OAM_topological_charge_ell"] == 2 and abs(oam["metrics"]["measured_phase_winding"] - 2.0) < 0.05
        assert oam["metrics"]["OAM_mode_purity_pct"] > 95.0 and Path(oam["metrics"]["gds_path"]).is_file()
        om_c = simulate_mrr_optomechanics_transducer(MRROptomechConfig(mode="cavity_optomechanics", laser_power_mw=4.0))
        assert om_c["metrics"]["ground_state_cooled"] and om_c["metrics"]["final_cooled_phonons_n_f"] < 1.0
        om_q = simulate_mrr_optomechanics_transducer(MRROptomechConfig(mode="quantum_transducer"))
        assert om_q["metrics"]["quantum_enabled_Nadd_lt_1"] and om_q["metrics"]["quantum_efficiency_pct"] > 1.0
        tp_1d = simulate_topological_mrr_lattice(TopologicalMRRConfig(mode="ssh_1d", export_gds_path=str(tp / "ssh.gds")))
        assert tp_1d["metrics"]["topological_protection_verified"] and tp_1d["metrics"]["max_edge_drift_under_disorder_GHz"] == 0.0
        assert Path(tp_1d["metrics"]["gds_path"]).is_file()
        tp_2d = simulate_topological_mrr_lattice(TopologicalMRRConfig(mode="hafezi_2d_qh", export_gds_path=str(tp / "hafezi.gds")))
        assert tp_2d["metrics"]["chiral_directionality_dB"] > 4.0 and tp_2d["metrics"]["edge_field_confinement_pct"] > 60.0
        assert Path(tp_2d["metrics"]["gds_path"]).is_file()

        # 5. Silicon MRR Photonic Reservoir (Held-Out XOR), 8x8 Switch Fabric (+GDS), Nanoparticle Sizing (0% err) & Dual-Comb DCS
        pr_xor = simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(mode="photonic_reservoir", prc_task="delayed_xor"))
        assert pr_xor["metrics"]["heldout_test_accuracy_pct"] >= 92.0 and pr_xor["metrics"]["heldout_test_NMSE"] < 0.25
        sw_8 = simulate_mrr_reservoir_and_switch(MRRSystemAppConfig(mode="switch_fabric", switch_ports_n=8, export_gds_path=str(tp / "sw8.gds")))
        assert sw_8["metrics"]["total_microrings"] == 64 and sw_8["metrics"]["worst_case_IL_dB"] < 5.0 and Path(sw_8["metrics"]["gds_path"]).is_file()
        np_m = simulate_mrr_nanoparticle_and_dcs(MRRSensingSpecConfig(mode="nanoparticle_sizing", particle_radius_nm=45.0))
        assert abs(np_m["metrics"]["retrieved_radius_nm"] - 45.0) < 0.05 and np_m["metrics"]["sizing_error_pct"] < 0.1
        dcs_m = simulate_mrr_nanoparticle_and_dcs(MRRSensingSpecConfig(mode="dual_comb_spectroscopy", gas_species="HCN"))
        assert dcs_m["metrics"]["absorbance_R2"] > 0.999 and dcs_m["metrics"]["RF_compression_factor"] == 5000.0

        # 6. Zero commercial runtime imports inside src/microring/*.py (AST-verified)
        import ast as _ast
        src_dir = Path(__file__).resolve().parents[1] / "src" / "microring"
        for pyf in src_dir.glob("*.py"):
            tree = _ast.parse(pyf.read_text(encoding="utf-8"))
            for node in _ast.walk(tree):
                if isinstance(node, _ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in {"lumapi", "mph", "pyaedt"}, f"Commercial import {alias.name} in {pyf.name}"
                elif isinstance(node, _ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in {"lumapi", "mph", "pyaedt"}, f"Commercial import {node.module} in {pyf.name}"

        # 7. Bilingual Copilot + HTTP /api/frontier_physics + 5 New MCP Tools (#37-#41, < 620 chars)
        c_en = process_chat_turn(create_initial_session(lang="en"), "Design an angular-grating OAM vortex beam MRR emitter", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "oam_vortex_mrr"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "仿真克尔对称性破缺无磁光隔离器", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "opo_kerr_ssb"

    async def _check_v314_http() -> None:
        for analysis_k in ("vernier_sil_laser", "mrr_gyroscope", "mrr_mwp", "eo_comb_sfd", "opo_kerr_ssb", "oam_vortex_mrr", "optomech_transducer", "topological_mrr", "reservoir_switch", "nanoparticle_dcs"):
            st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": analysis_k})
            assert st == 200 and "metrics" in json.loads(body), f"HTTP frontier failed for {analysis_k}"

    asyncio.run(_check_v314_http())

    for tool_name, args in [
        ("microring_vernier_sil_gyro", {"analysis": "rfog"}),
        ("microring_mrr_mwp", {"mode": "ttd_obfn"}),
        ("microring_eocomb_opo_ssb", {"analysis": "kerr_ssb_isolator"}),
        ("microring_oam_optomech_topo", {"analysis": "ssh_1d"}),
        ("microring_reservoir_switch_sensing", {"analysis": "nanoparticle_sizing"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 801, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v315_lab_inversion_fdfd_mpw_lvs_cryo_snspd_iiiv_and_45mcp() -> None:
    import gdstk as _gdstk
    from microring import (
        CryoSNSPDConfig,
        Generic2DFDFDConfig,
        HeterogeneousIIIVConfig,
        LabInversionConfig,
        MPWFloorplanConfig,
        QuantumLossJitterConfig,
        simulate_chip_floorplan_or_optical_lvs,
        simulate_cryo_photonics_and_snspd,
        simulate_generic_2d_fdfd,
        simulate_heterogeneous_iiiv_taper,
        simulate_lab_data_inversion,
        simulate_quantum_loss_chain_and_comb_jitter,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        vna = simulate_lab_data_inversion(LabInversionConfig(mode="vna_s2p_deembed"))
        assert abs(vna["metrics"]["extracted_Z0_ohm"] - 48.5) < 1.0 and abs(vna["metrics"]["extracted_L_wirebond_nH"] - 0.22) < 0.02
        sf = simulate_lab_data_inversion(LabInversionConfig(mode="sharkfin_fit"))
        assert abs(sf["metrics"]["extracted_R_th_K_per_mW"] - 1.85) / 1.85 < 0.06 and sf["metrics"]["fit_R2"] > 0.98
        tr = simulate_lab_data_inversion(LabInversionConfig(mode="transient_step_fit"))
        assert tr["metrics"]["selected_model_BIC"] == "bi_exponential" and abs(tr["metrics"]["tau_fast_us"] - 4.5) < 0.4
        ov = simulate_lab_data_inversion(LabInversionConfig(mode="lab_vs_sim_overlay"))
        assert ov["metrics"]["pearson_r"] > 0.98

        mmi_gds = tp / "fdfd_mmi.gds"
        r_mmi = simulate_generic_2d_fdfd(Generic2DFDFDConfig(structure="mmi_1x2", num_wavelengths=3, export_gds_path=str(mmi_gds)))
        assert r_mmi["metrics"]["total_transmission_pct"] > 85.0 and r_mmi["metrics"]["passivity_sum"] <= 1.02
        assert mmi_gds.is_file() and len(r_mmi["field_2d"]["intensity_norm"]) > 10
        r_b90 = simulate_generic_2d_fdfd(Generic2DFDFDConfig(structure="bend_90", num_wavelengths=1))
        assert r_b90["metrics"]["total_transmission_pct"] > 90.0 and r_b90["metrics"]["reflection_S11_dB"] < -20.0
        r_imp = simulate_generic_2d_fdfd(Generic2DFDFDConfig(structure="gds_import", gds_path=str(mmi_gds), output_port_ys_um=[0.6, -0.6], num_wavelengths=1))
        assert r_imp["metrics"]["total_transmission_pct"] > 75.0

        mpw_gds = tp / "mpw_die.gds"
        mpw = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="mpw_floorplan", export_gds_path=str(mpw_gds)))
        assert mpw_gds.is_file() and mpw["metrics"]["cmp_dummy_tiles"] > 500 and mpw["metrics"]["cmp_density_window_pass"]
        lvs_ok = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="optical_lvs", gds_path=str(mpw_gds), min_bend_radius_um=5.0))
        assert lvs_ok["metrics"]["optical_lvs_clean"] is True and lvs_ok["metrics"]["bend_radius_violations"] == 0
        bad_gds = tp / "mpw_bad.gds"
        lib = _gdstk.read_gds(str(mpw_gds))
        lib.top_level()[0].add(_gdstk.ellipse((250.0, 250.0), 2.225, inner_radius=1.775, tolerance=0.01, layer=1))
        lib.write_gds(str(bad_gds))
        lvs_bad = simulate_chip_floorplan_or_optical_lvs(MPWFloorplanConfig(mode="optical_lvs", gds_path=str(bad_gds), min_bend_radius_um=5.0))
        assert lvs_bad["metrics"]["optical_lvs_clean"] is False and lvs_bad["metrics"]["bend_radius_violations"] >= 1

        cryo = simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(mode="cryo_tuning_audit", temperature_k=4.0))
        assert cryo["metrics"]["dn_dT_collapse_factor"] > 1e4 and cryo["metrics"]["thermo_optic_viable"] is False
        snspd = simulate_cryo_photonics_and_snspd(CryoSNSPDConfig(mode="waveguide_snspd", export_gds_path=str(tp / "snspd.gds")))
        assert snspd["metrics"]["modal_absorption_dB_per_um"] > 0.5 and snspd["metrics"]["system_detection_eff_SDE_pct"] > 70.0 and Path(snspd["metrics"]["gds_path"]).is_file()
        iiiv = simulate_heterogeneous_iiiv_taper(HeterogeneousIIIVConfig(export_gds_path=str(tp / "iiiv.gds")))
        assert 0.35 < iiiv["metrics"]["crossover_si_width_um"] < 1.15 and iiiv["metrics"]["max_IIIV_confinement_pct"] > 65.0 and Path(iiiv["metrics"]["gds_path"]).is_file()
        ql = simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(mode="quantum_loss_chain"))
        assert 1.5 < ql["metrics"]["measured_squeezing_dB"] < ql["metrics"]["onchip_squeezing_dB"] and ql["metrics"]["HOM_visibility_pct"] > 70.0
        jt = simulate_quantum_loss_chain_and_comb_jitter(QuantumLossJitterConfig(mode="microcomb_timing_jitter"))
        assert jt["metrics"]["phase_noise_1MHz_dBc_Hz"] < -110.0 and jt["metrics"]["rms_timing_jitter_1k_10M_fs"] < 200.0

        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate waveguide NbN SNSPD detector on SOI", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "cryo_snspd"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "对实测鲨鱼鳍拟合提取热阻", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "lab_inversion"

        async def _check_v315_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"btn-fr-gds" in b0 and b"drawHeatmapPlot" in b0 and b"<optgroup" in b0
            for ak in ("lab_inversion", "generic_2d_fdfd", "mpw_floorplan", "cryo_snspd", "heterogeneous_iiiv", "quantum_loss_jitter"):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak, "export_gds": True})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d
                if ak in ("generic_2d_fdfd", "mpw_floorplan", "cryo_snspd", "heterogeneous_iiiv"):
                    assert "gds_download_url" in d, f"Missing gds_download_url for {ak}"

        asyncio.run(_check_v315_http())

    for tool_name, args in [
        ("microring_lab_inversion", {"mode": "vna_s2p_deembed"}),
        ("microring_generic_2d_fdfd", {"structure": "mmi_1x2", "num_wavelengths": 1}),
        ("microring_mpw_floorplan_lvs", {"mode": "optical_lvs"}),
        ("microring_cryo_snspd_iiiv", {"analysis": "waveguide_snspd"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 901, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v316_ramzi_suite_and_multi_mrr_47mcp() -> None:
    from microring import (
        MultiMRRConfig,
        RAMZIConfig,
        simulate_multi_mrr_suite,
        simulate_ramzi_suite,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. Active Linearized RAMZI (Dual-Ring Push-Pull exact lossless root + finite-loss SFDR3 + Single-Ring)
        r_pp0 = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_linearized_modulator", ramzi_arch="dual_ring_push_pull", alpha_loss_db_per_cm=0.0))
        assert abs(r_pp0["metrics"]["optimal_kappa_power"] - 0.75) < 1e-4
        r_pp = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_linearized_modulator", ramzi_arch="dual_ring_push_pull", export_gds_path=str(tp / "ramzi_pp.gds")))
        assert r_pp["metrics"]["SFDR3_gain_over_MZM_dB"] > 12.0 and r_pp["metrics"]["RAMZI_IMD3_slope"] > 4.5
        assert Path(r_pp["metrics"]["gds_path"]).is_file()
        r_sr = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_linearized_modulator", ramzi_arch="single_ring", core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45, ring_radius_um=15.0))
        assert r_sr["metrics"]["SFDR3_gain_over_MZM_dB"] > 8.0 and abs(r_sr["metrics"]["residual_d3T_dphi3"]) < 1e-3

        # 2. Multi-Ring Box-Like IIR RAMZI Filter (Elliptic N=3 & N=5 exact all-pass decomposition)
        r_e3 = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_box_filter", filter_prototype="elliptic", filter_order_n=3, core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45, ring_radius_um=12.0, export_gds_path=str(tp / "ramzi_e3.gds")))
        assert r_e3["metrics"]["lossless_IIR_identity_max_err"] < 1e-12 and r_e3["metrics"]["stopband_rejection_dB"] > 28.0 and Path(r_e3["metrics"]["gds_path"]).is_file()
        r_e5 = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_box_filter", filter_prototype="elliptic", filter_order_n=5, bw_fraction_of_fsr=0.45, core_material="Si", film_height_um=0.22, slab_height_um=0.0, ring_width_um=0.45, ring_radius_um=12.0))
        assert r_e5["metrics"]["lossless_IIR_identity_max_err"] < 1e-12 and r_e5["metrics"]["shape_factor_BW1_over_BW20"] > 0.88

        # 3. Large-Signal RAMZI vs MZM PAM4 Eye, RLM & TDECQ
        r_pam = simulate_ramzi_suite(RAMZIConfig(analysis="ramzi_large_signal_link", modulation_format="PAM4", baud_rate_gbaud=56.0, modulation_depth=0.82))
        assert r_pam["metrics"]["RAMZI_RLM"] > r_pam["metrics"]["MZM_RLM"] + 0.08
        assert r_pam["metrics"]["RAMZI_TDECQ_dB"] < r_pam["metrics"]["MZM_TDECQ_dB"]
        assert len(r_pam["eye_diagram_eq"]["traces_mA"]) >= 16

        # 4. Arbitrary Multi-MRR Networks (all 5 topologies + passivity + GDS)
        for topo in ("crow_chain", "scissor_array", "grid_2d", "nested_concentric", "taiji_feedback"):
            m_net = simulate_multi_mrr_suite(MultiMRRConfig(analysis="coupled_mrr_network", network_topology=topo, export_gds_path=str(tp / f"mmrr_{topo}.gds")))
            assert m_net["metrics"]["max_passivity_T_plus_D"] <= 1.005 and Path(m_net["metrics"]["gds_path"]).is_file()

        # 5. CRIT/EIT Slow-Light vs Autler-Townes Splitting
        m_eit = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_eit_ats_fano", eit_inter_ring_gap_um=0.44))
        assert m_eit["metrics"]["mu_over_mu_crit"] < 1.0 and m_eit["metrics"]["EIT_contrast_dB"] > 28.0 and m_eit["metrics"]["slow_light_factor_S"] > 80.0
        m_ats = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_eit_ats_fano", eit_inter_ring_gap_um=0.18))
        assert m_ats["metrics"]["mu_over_mu_crit"] > 1.0

        # 6. Multi-Ring 3R Vernier & 8-Ch 2nd-Order WDM Bank
        m_v3 = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_vernier_wdm", vernier_mode="vernier_cascade", num_rings=3))
        assert m_v3["metrics"]["vernier_expansion_factor_x"] == 30.0 and m_v3["metrics"]["extended_FSR_nm"] > 180.0 and m_v3["metrics"]["interstitial_SMSR_dB"] > 20.0
        m_wdm = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_vernier_wdm", vernier_mode="wdm_mux_bank", wdm_channels=8, wdm_order_per_channel=2, export_gds_path=str(tp / "wdm8.gds")))
        assert m_wdm["metrics"]["drop_IL_dB"] < 1.5 and m_wdm["metrics"]["adjacent_crosstalk_dB"] < -25.0 and Path(m_wdm["metrics"]["gds_path"]).is_file()

        # 7. Wafer Fabrication Disorder Monte-Carlo + Thermal-Crosstalk Auto-Alignment
        m_dis = simulate_multi_mrr_suite(MultiMRRConfig(analysis="multi_mrr_disorder_tuning", num_rings=4, disorder_sigma_w_nm=2.0))
        assert m_dis["metrics"]["yield_1dB_after_pct"] == 100.0 and m_dis["metrics"]["worst_ripple_after_dB"] < 0.6

        # 8. Copilot EN/ZH Routing + ASGI HTTP + 47-MCP Compact Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "Design linearized dual-ring RAMZI modulator for high SFDR3", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "ramzi_linearized_modulator"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "多微环工艺失配热对准仿真", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "multi_mrr_disorder_tuning"

        async def _check_v316_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"ramzi_linearized_modulator" in b0 and b"coupled_mrr_network" in b0
            for ak in (
                "ramzi_linearized_modulator", "ramzi_box_filter", "ramzi_large_signal_link",
                "coupled_mrr_network", "multi_mrr_eit_ats_fano", "multi_mrr_vernier_wdm", "multi_mrr_disorder_tuning",
            ):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d
                if ak != "multi_mrr_disorder_tuning":
                    assert "gds_download_url" in d, f"Missing gds_download_url for {ak}"

        asyncio.run(_check_v316_http())

    for tool_name, args in [
        ("microring_ramzi_suite", {"analysis": "ramzi_box_filter", "filter_order_n": 3}),
        ("microring_multi_mrr", {"analysis": "multi_mrr_vernier_wdm", "vernier_mode": "wdm_mux_bank"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 916, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v317_ramzi_multi_mrr_eom_and_coupled_nonlinear_49mcp() -> None:
    from microring import (
        COUPLED_NONLINEAR_CATALOG,
        RAMZI_EOM_ANALYSIS_CATALOG,
        CoupledCavityNonlinearConfig,
        RAMZIMultiMRREOMConfig,
        simulate_coupled_cavity_nonlinear,
        simulate_ramzi_multi_mrr_eom,
    )

    assert len(RAMZI_EOM_ANALYSIS_CATALOG) == 4 and len(COUPLED_NONLINEAR_CATALOG) == 5

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. Multiphysics Si-PN TCAD Co-Optimized RAMZI EOM (beats both real MZM & naive 0.75/pi RAMZI!)
        mp_si = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(
            analysis="multiphysics_ramzi_eom", platform_mode="si_pn_depletion",
            export_gds_path=str(tp / "mp_si.gds"),
        ))
        assert mp_si["metrics"]["SFDR3_gain_over_MZM_dB"] > 20.0
        assert mp_si["metrics"]["coopt_vs_naive_gain_dB"] > 25.0
        assert Path(mp_si["metrics"]["gds_path"]).is_file()

        # 2. Photonic Molecule Dual-MRR EO Frequency Shifter / CS-SSB (non-RWA Floquet)
        pm = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(
            analysis="photonic_molecule_eo", export_gds_path=str(tp / "pm_eo.gds"),
        ))
        assert pm["metrics"]["peak_rabi_conversion_eff_pct"] > 75.0
        assert pm["metrics"]["carrier_suppression_dB"] > 15.0
        assert pm["metrics"]["unwanted_sideband_suppression_dB"] > 25.0
        assert pm["metrics"]["total_energy_conservation"] <= 1.001 and Path(pm["metrics"]["gds_path"]).is_file()

        # 3. CROW Slow-Light Traveling-Wave EOM (exact S = pi/(2*sqrt(kappa)) & velocity-matching ordering)
        cr_eom = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(
            analysis="crow_slow_light_eom", crow_core_material="LN_Xcut", export_gds_path=str(tp / "crow_eom.gds"),
        ))
        assert abs(cr_eom["metrics"]["slow_light_factor_S"] - np.pi) < 0.01
        assert cr_eom["metrics"]["BW_3dBe_velocity_matched_GHz"] > cr_eom["metrics"]["BW_3dBe_TRail_GHz"] > cr_eom["metrics"]["BW_3dBe_std_CPW_GHz"]
        assert Path(cr_eom["metrics"]["gds_path"]).is_file()

        # 4. 5th-Order SFDR5 Dual-Drive RAMZI (7:1 IMD slope) & Coherent I/Q RAMZI 16-QAM EVM
        sf5 = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(
            analysis="high_order_ramzi_and_iq", high_order_mode="sfdr5_cascaded_ramzi",
            export_gds_path=str(tp / "sfdr5.gds"),
        ))
        assert sf5["metrics"]["residual_c3_over_c1"] < 1e-10 and sf5["metrics"]["residual_c5_over_c1"] < 1e-10
        assert sf5["metrics"]["SFDR5_IMD3_slope"] > 6.5 and sf5["metrics"]["SFDR_gain_over_MZM_dB"] > 24.0
        assert Path(sf5["metrics"]["gds_path"]).is_file()

        iq = simulate_ramzi_multi_mrr_eom(RAMZIMultiMRREOMConfig(
            analysis="high_order_ramzi_and_iq", high_order_mode="iq_ramzi_qam", qam_order=16,
            export_gds_path=str(tp / "iq.gds"),
        ))
        assert iq["metrics"]["nonlinear_EVM_reduction_x"] > 3.5
        assert iq["metrics"]["IQ_RAMZI_EVM_total_pct"] < iq["metrics"]["IQ_MZM_EVM_total_pct"]
        assert Path(iq["metrics"]["gds_path"]).is_file()

        # 5. Coupled Dual-Ring SSFM LLE (Pump-Recycled >25% + Dimer Soliton + AMX-DW)
        lle_he = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="coupled_dual_ring_lle", lle_regime="high_eff_pump_recycled",
            export_gds_path=str(tp / "lle_he.gds"),
        ))
        lle_dm = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="coupled_dual_ring_lle", lle_regime="dimer_soliton_molecule",
        ))
        lle_dw = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="coupled_dual_ring_lle", lle_regime="tunable_amx_dw",
        ))
        assert lle_he["metrics"]["pump_to_comb_efficiency_pct"] > 25.0 and lle_he["metrics"]["comb_lines_above_m60dBm"] >= 50
        assert lle_dm["metrics"]["ring2_energy_share_pct"] > 35.0 and lle_dm["metrics"]["comb_lines_above_m60dBm"] >= 80
        assert lle_dw["metrics"]["comb_lines_above_m60dBm"] >= 80 and Path(lle_he["metrics"]["gds_path"]).is_file()

        # 6. CROW Slow-Light Nonlinear (S^4 FWM & S^2 SHG)
        cfwm = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(analysis="crow_slow_light_nonlinear", nl_process="fwm_chi3"))
        cshg = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(analysis="crow_slow_light_nonlinear", nl_process="shg_chi2"))
        assert cfwm["metrics"]["enhancement_at_N_opt_dB"] > 20.0 and cshg["metrics"]["enhancement_at_N_opt_dB"] > 10.0

        # 7. Dichroic RAMZI/MZI Nonlinear Cavity (TFLN SHG & 4H-SiC FWM-BS)
        dt = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="dichroic_ramzi_nonlinear_cavity", dichroic_process="tfln_shg_1550_775",
            export_gds_path=str(tp / "dich_tfln.gds"),
        ))
        assert dt["metrics"]["net_conversion_boost_over_point_coupler_x"] > 40.0 and Path(dt["metrics"]["gds_path"]).is_file()

        # 8. Auxiliary-Ring AMX Exact Phase Matching & Dual Coupled Kerr Optical Diode
        amx = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="multi_ring_phase_matching", export_gds_path=str(tp / "amx.gds"),
        ))
        assert amx["metrics"]["residual_mismatch_after_GHz"] == 0.0 and amx["metrics"]["conversion_boost_x"] > 30.0
        assert Path(amx["metrics"]["gds_path"]).is_file()

        kd = simulate_coupled_cavity_nonlinear(CoupledCavityNonlinearConfig(
            analysis="coupled_kerr_optical_diode", export_gds_path=str(tp / "kerr_diode.gds"),
        ))
        assert kd["metrics"]["linear_reciprocity_err"] < 1e-13 and kd["metrics"]["peak_nonreciprocal_contrast_dB"] > 15.0
        assert Path(kd["metrics"]["gds_path"]).is_file()

        # 9. Copilot EN/ZH Routing + ASGI HTTP (72 Live Modes) + 49-MCP Compact Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate SFDR5 dual-drive RAMZI modulator", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "high_order_ramzi_and_iq"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "克尔双环光二极管仿真", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "coupled_kerr_optical_diode"

        async def _check_v317_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"multiphysics_ramzi_eom" in b0 and b"coupled_dual_ring_lle" in b0
            for ak in (
                "high_order_ramzi_and_iq", "crow_slow_light_nonlinear",
                "multi_ring_phase_matching", "coupled_kerr_optical_diode",
            ):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d
                if ak != "crow_slow_light_nonlinear":
                    assert "gds_download_url" in d, f"Missing gds_download_url for {ak}"

        asyncio.run(_check_v317_http())

    for tool_name, args in [
        ("microring_ramzi_multi_mrr_eom", {"analysis": "high_order_ramzi_and_iq", "high_order_mode": "sfdr5_cascaded_ramzi"}),
        ("microring_coupled_cavity_nonlinear", {"analysis": "multi_ring_phase_matching"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 917, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v318_multi_mechanism_comb_and_engineering_51mcp() -> None:
    """Verify v3.18.0 Multi-Mechanism Comb (6 engines), Octave Pulley/OFD & 9-Platform Benchmark + 51-MCP + 80 UI Modes."""
    from microring.multi_mechanism_comb import MultiMechanismCombConfig, simulate_multi_mechanism_comb
    from microring.comb_engineering_suite import CombEngineeringConfig, simulate_comb_engineering_suite
    from microring.waveguide_nonlinear_gnlse import GNLSEConfig, simulate_gnlse_supercontinuum
    from microring.mcp_server import handle_mcp_request
    from microring.copilot import create_initial_session, process_chat_turn

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. Chi(2)-Chi(3) Dual-Envelope Quadratic / Pockels Microcomb (f + 2f)
        c2_p = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="chi2_quadratic_comb", submode="pockels_soliton_dual_band", core_material="LN_Xcut",
            export_gds_path=str(tp / "chi2_pockels.gds"),
        ))
        c2_n = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="chi2_quadratic_comb", submode="cascaded_chi2_normal_disp", core_material="LN_Xcut",
        ))
        assert c2_p["metrics"]["cascaded_n2_eff_over_n2"] > 100.0 and c2_p["metrics"]["self_referenced_f2f_ready"] is True
        assert c2_p["metrics"]["fundamental_comb_lines_45dB"] >= 40 and c2_p["metrics"]["second_harmonic_comb_lines_45dB"] >= 40
        assert c2_n["metrics"]["cascaded_n2_eff_over_n2"] < -100.0 and c2_n["metrics"]["self_referenced_f2f_ready"] is True
        assert Path(c2_p["metrics"]["gds_path"]).is_file()

        # 2. EO + Kerr Hybrid & Synchronous Pulse-Pumped Comb
        eo_k = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="eo_kerr_hybrid_comb", submode="eo_pinned_kerr_soliton", core_material="LN_Xcut",
            export_gds_path=str(tp / "eo_kerr.gds"),
        ))
        pu_k = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="eo_kerr_hybrid_comb", submode="pulse_pumped_sync_comb", core_material="Si3N4",
        ))
        assert eo_k["metrics"]["spectral_broadening_ratio"] > 2.5 and eo_k["metrics"]["n_RF_cpw"] > 1.2
        assert pu_k["metrics"]["hybrid_comb_lines_35dB"] >= 50 and pu_k["metrics"]["hybrid_conversion_eff_pct"] > 5.0
        assert Path(eo_k["metrics"]["gds_path"]).is_file()

        # 3. PhCR Bidirectional CW/CCW Platicon & Turnkey SIL Soliton
        phcr = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="phcr_bidirectional_comb", core_material="LT_Xcut", phcr_corrugation_nm=6.0,
            export_gds_path=str(tp / "phcr_lt.gds"),
        ))
        assert phcr["metrics"]["deterministic_self_starting"] is True and phcr["metrics"]["platicon_conversion_eff_pct"] > 15.0
        assert Path(phcr["metrics"]["gds_path"]).is_file()

        sil = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="turnkey_sil_soliton", core_material="Si3N4", export_gds_path=str(tp / "sil_comb.gds"),
        ))
        assert sil["metrics"]["turnkey_achieved"] is True and sil["metrics"]["turnkey_phase_window_deg"] >= 60.0
        assert sil["metrics"]["linewidth_narrowing_factor"] > 20.0 and Path(sil["metrics"]["gds_path"]).is_file()

        # 4. Crystalline Raman-vs-Kerr FSR Avoidance / Stokes Soliton & Cascaded SBS Comb
        ram = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="raman_brillouin_comb", submode="raman_kerr_competition", core_material="4H-SiC", ring_radius_um=35.0,
        ))
        sbs = simulate_multi_mechanism_comb(MultiMechanismCombConfig(
            mode="raman_brillouin_comb", submode="cascaded_sbs_comb", core_material="Si3N4", q_int=1e7, q_ext=1e7, pump_power_mw=60.0,
        ))
        assert ram["metrics"]["kerr_dominates_at_optimal_R"] is True and ram["metrics"]["raman_suppression_dynamic_range_x"] > 5.0
        assert sbs["metrics"]["cascaded_stokes_orders"] >= 4 and sbs["metrics"]["stokes_1_linewidth_Hz"] < 100.0

        # 5. Gain-Cavity Haus / CQGLE Mode-Locked Laser Comb (AM Pulse & FM Flat-Top)
        am = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="mode_locked_laser_comb", submode="passive_am_mll", mll_gain_platform="InP_MQW"))
        fm = simulate_multi_mechanism_comb(MultiMechanismCombConfig(mode="mode_locked_laser_comb", submode="fm_chirped_comb", mll_gain_platform="QD_on_Si"))
        assert am["metrics"]["comb_regime"] == "AM_mode_locked_pulse" and am["metrics"]["pulse_fwhm_ps"] < 2.0
        assert fm["metrics"]["comb_regime"] == "FM_chirped_flat_top" and fm["metrics"]["AM_modulation_index"] < 0.50

        # 6. Octave f-2f + Broadband Pulley Coupler + OFD + 9-Platform Benchmark + Parasitic Audits + AlGaAs GNLSE Fix
        oct_r = simulate_comb_engineering_suite(CombEngineeringConfig(
            mode="octave_f2f_pulley_comb", core_material="Si3N4", export_gds_path=str(tp / "pulley_oct.gds"),
        ))
        assert oct_r["metrics"]["octave_span"] > 0.80 and oct_r["metrics"]["pulley_short_DW_recovery_dB"] > 8.0
        assert oct_r["metrics"]["f2f_pll_lock_ready"] is True and oct_r["metrics"]["OFD_phase_noise_10kHz_dBc_Hz"] < -80.0
        assert Path(oct_r["metrics"]["gds_path"]).is_file()

        b_pr = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="tfln_vs_litao3_pr"))
        b_3pa = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="algaas_3pa_thermal"))
        b_pin = simulate_comb_engineering_suite(CombEngineeringConfig(mode="material_comb_benchmark", submode="si_pin_sweepout"))
        assert b_pr["metrics"]["platforms_benchmarked"] == 9 and b_pr["metrics"]["lowest_Pth_platform"] == "AlGaAs"
        assert b_pr["metrics"]["case_A_pr_shift_GHz"] > 10.0 * max(b_pr["metrics"]["case_B_pr_shift_GHz"], 1e-6)
        assert b_3pa["metrics"]["case_B_free_carrier_cm3"] > 1e10
        assert b_pin["metrics"]["case_B_tau_fc_ns"] < 0.05 and b_pin["metrics"]["case_B_free_carrier_cm3"] < 0.3 * b_pin["metrics"]["case_A_free_carrier_cm3"]

        g_al = simulate_gnlse_supercontinuum(GNLSEConfig(core_material="AlGaAs", film_height_um=0.40, waveguide_width_um=0.70, waveguide_length_mm=3.0, peak_power_w=12.0))
        assert g_al["metrics"]["gamma_Kerr_W_per_m"] > 300.0 and g_al["metrics"]["SC_20dB_octaves"] > 1.0

        # 7. Copilot EN/ZH Routing + ASGI HTTP (80 Live Modes) + 51-MCP Compact Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "Simulate Chi2 Pockels dual-band quadratic comb", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "chi2_quadratic_comb"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "倍频程滑轮耦合光梳和光学分频相噪", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "octave_f2f_pulley_comb"

        async def _check_v318_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"chi2_quadratic_comb" in b0 and b"octave_f2f_pulley_comb" in b0
            for ak in ("chi2_quadratic_comb", "phcr_bidirectional_comb", "mode_locked_laser_comb", "octave_f2f_pulley_comb"):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d and "gds_download_url" in d, f"Missing metrics/gds for {ak}"

        asyncio.run(_check_v318_http())

    for tool_name, args in [
        ("microring_multi_mechanism_comb", {"mode": "mode_locked_laser_comb", "submode": "passive_am_mll"}),
        ("microring_comb_engineering_suite", {"mode": "octave_f2f_pulley_comb", "core_material": "Si3N4"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 918, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v319_swg_phc_slot_rcwa_coherent_td_dml_56mcp() -> None:
    """Verify v3.19.0 SWG, 1D/2D PhC, Slot/HPW, RCWA/Metalens, Sagnac/Codegen, Coherent, TD-PIC & DML + 56-MCP + 92 UI Modes."""
    from microring import (
        CoherentTDDMLConfig,
        PhCNanocavityConfig,
        SWGSuiteConfig,
        SlotPlasmonicRCWAConfig,
        generate_foundry_scripts,
        simulate_coherent_td_dml_suite,
        simulate_phc_nanocavity_suite,
        simulate_slot_plasmonic_rcwa,
        simulate_swg_photonics_suite,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. SWG Photonics Suite (Broadband DC, Compact MMI, PBS, Edge/Single-Etch GC & Trapezoidal Anti-Bend-Loss SWG-MRR)
        swg_dc = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_dc", export_gds_path=str(tp / "swg_dc.gds")))
        swg_mmi = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_mmi"))
        swg_pbs = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_broadband_dc_mmi", submode="swg_pbs"))
        swg_gc = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_io_couplers", submode="swg_grating_coupler"))
        swg_tr = simulate_swg_photonics_suite(SWGSuiteConfig(mode="swg_trapezoidal_bend_mrr", export_gds_path=str(tp / "swg_mrr.gds")))
        assert swg_dc["metrics"]["bandwidth_gain_x"] > 3.0 and Path(swg_dc["metrics"]["gds_path"]).is_file()
        assert swg_mmi["metrics"]["footprint_compression_x"] > 1.5 and swg_mmi["metrics"]["bandwidth_gain_x"] > 1.8
        assert swg_pbs["metrics"]["PER_TE_at_1550_dB"] > 20.0 and swg_pbs["metrics"]["PER_TM_at_1550_dB"] > 20.0
        assert swg_gc["metrics"]["single_etch_full_depth_nm"] == 220.0 and swg_gc["metrics"]["bandwidth_1dB_nm"] > 25.0
        assert swg_tr["metrics"]["bend_loss_reduction_x"] > 3.0 and swg_tr["metrics"]["SWG_MRR_Q_boost_x"] > 3.0 and Path(swg_tr["metrics"]["gds_path"]).is_file()

        # 2. 1D & 2D PhC Suite (Quan-Loncar 1D Nanobeam, 2D PWE Bands / W1 Slow-Light / Akahane L3, Valley-Hall C6->C3)
        nb = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_1d_nanobeam_cavity", submode="dielectric_mode", export_gds_path=str(tp / "nb.gds")))
        w1 = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_2d_pwe_bands_cavity", submode="w1_slow_light"))
        l3 = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_2d_pwe_bands_cavity", submode="l3_purcell_cavity", export_gds_path=str(tp / "l3.gds")))
        vh = simulate_phc_nanocavity_suite(PhCNanocavityConfig(mode="phc_valley_hall_topological", export_gds_path=str(tp / "vh.gds")))
        assert nb["metrics"]["Q_radiation"] > 1e5 and nb["metrics"]["Purcell_factor_Fp"] > 500.0 and Path(nb["metrics"]["gds_path"]).is_file()
        assert w1["metrics"]["TE_bandgap_ratio_pct"] > 18.0 and w1["metrics"]["operating_slow_light_ng"] > 20.0
        assert l3["metrics"]["Akahane_Q_boost_x"] > 5.0 and Path(l3["metrics"]["gds_path"]).is_file()
        assert vh["metrics"]["C6_Dirac_degeneracy_err"] < 0.005 and vh["metrics"]["domain_wall_delta_Cv"] == 1.0 and vh["metrics"]["topological_protection_gain_dB"] > 3.0

        # 3. 2D Vector FEM Slot/Au HPW, Strict 1D RCWA (TE/TM) & Hyperbolic Metalens, Sagnac & Codegen
        vs = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="slot_hybrid_plasmonic_wg", submode="vertical_slot_soh", export_gds_path=str(tp / "vslot.gds")))
        hpw = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="slot_hybrid_plasmonic_wg", submode="hybrid_plasmonic_hpw", slot_gap_nm=40.0, slot_index=1.444))
        rte = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="rcwa_metasurface_metalens", submode="rcwa_grating", rcwa_pol="TE"))
        rtm = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="rcwa_metasurface_metalens", submode="rcwa_grating", rcwa_pol="TM"))
        ml = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="rcwa_metasurface_metalens", submode="metalens_design", export_gds_path=str(tp / "ml.gds")))
        sg = simulate_slot_plasmonic_rcwa(SlotPlasmonicRCWAConfig(mode="sagnac_loop_and_codegen", submode="sagnac_folded_cavity"))
        sc = generate_foundry_scripts("mrr_pulley", params={"core_material": "Si3N4", "wavelength_nm": 1550.0})
        assert 1.75 <= vs["metrics"]["n_eff_TE0"] <= 1.92 and vs["metrics"]["slot_confinement_pct"] > 22.0 and Path(vs["metrics"]["gds_path"]).is_file()
        assert 2.05 <= hpw["metrics"]["n_eff_real"] <= 2.25 and hpw["metrics"]["n_eff_imag"] > 0.002 and hpw["metrics"]["normalized_mode_area_Aeff_A0"] < 0.15
        assert rte["metrics"]["max_unitarity_err"] < 1e-10 and rtm["metrics"]["max_unitarity_err"] < 1e-10
        assert ml["metrics"]["focusing_efficiency_pct"] > 40.0 and ml["metrics"]["Strehl_ratio"] > 0.5 and Path(ml["metrics"]["gds_path"]).is_file()
        assert sg["metrics"]["v_pi_folding_gain_x"] == 2.0 and "gdsfactory" in sc["gdsfactory_python"] and "findmodes" in sc["lumerical_lsf"]

        # 4. Coherent DP-QAM, Time-Domain PIC Circuit Netlist + Touchstone .s2p & DML Laser Dynamics
        c16 = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="coherent_dp_qam_link", submode="dp_16qam", export_gds_path=str(tp / "mmi4x4.gds")))
        td_s = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="pic_time_domain_netlist", submode="snp_blackbox_import"))
        dml = simulate_coherent_td_dml_suite(CoherentTDDMLConfig(mode="dml_laser_dynamics", submode="large_signal_chirp"))
        assert c16["metrics"]["passes_SD_FEC_2p0e2"] is True and Path(c16["metrics"]["gds_path"]).is_file()
        assert td_s["metrics"]["snp_blackbox_loaded"] is True and td_s["metrics"]["max_passivity_sigma"] <= 1.0001
        assert dml["metrics"]["relaxation_osc_fR_GHz"] > 8.0 and dml["metrics"]["small_signal_3dB_BW_GHz"] > 15.0 and dml["metrics"]["peak_to_peak_chirp_GHz"] > 5.0

        # 5. Copilot EN/ZH Routing + ASGI HTTP (92 Live Modes) + 56-MCP Compact Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "run RCWA metalens design at 1550 nm", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "rcwa_metasurface_metalens"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "设计一个梯形柱抗弯曲损耗 SWG 微环", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "swg_trapezoidal_bend_mrr"

        async def _check_v319_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"swg_trapezoidal_bend_mrr" in b0 and b"slot_hybrid_plasmonic_wg" in b0 and b"coherent_dp_qam_link" in b0
            for ak in ("swg_trapezoidal_bend_mrr", "phc_2d_pwe_bands_cavity", "slot_hybrid_plasmonic_wg", "coherent_dp_qam_link"):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d and "gds_download_url" in d, f"Missing metrics/gds for {ak}"

        asyncio.run(_check_v319_http())

    for tool_name, args in [
        ("microring_swg_photonics_suite", {"mode": "swg_trapezoidal_bend_mrr"}),
        ("microring_phc_nanocavity_suite", {"mode": "phc_valley_hall_topological"}),
        ("microring_slot_plasmonic_rcwa", {"mode": "rcwa_metasurface_metalens", "submode": "rcwa_grating"}),
        ("microring_coherent_td_dml_suite", {"mode": "dml_laser_dynamics", "submode": "small_signal_rin"}),
        ("microring_export_scripts", {"device": "mrr_pulley", "core_material": "Si"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 919, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v320_naf_pcm_bilayer_2drcwa_ising_quantum_eme_pml_yield_62mcp() -> None:
    """Test #38: Full v3.20.0 11-item cross-skill gap closure suite + 62-MCP + 106-UI + 56-material audit."""
    from microring.photonic_naf_pcm_suite import (
        PCMMultilevelConfig,
        PhotonicNAFConfig,
        simulate_pcm_multilevel_suite,
        simulate_photonic_naf_suite,
    )
    from microring.bilayer_ferroelectric_aom import (
        BilayerEOTOMRRConfig,
        SuspendedPiezoAOMConfig,
        simulate_bilayer_eo_to_mrr,
        simulate_suspended_piezo_aom_mzm,
    )
    from microring.metasurface_2d_midir_thz import (
        MidIRThermalPolaritonTHzConfig,
        RCWA2DMetasurfaceConfig,
        simulate_2d_rcwa_metasurface,
        simulate_midir_thermal_polariton_thz,
    )
    from microring.photonic_ising_bayesian_thermal import (
        PhotonicIsingBayesianConfig,
        ThermalGreenKernelConfig,
        simulate_multilayer_thermal_green_kernel,
        simulate_photonic_ising_bayesian,
    )
    from microring.quantum_nonlinear_advanced_suite import (
        ChirpedPPLNEFISHDriftConfig,
        IntegratedQuantumCircuitConfig,
        QuantumFWMBSOvercouplingConfig,
        simulate_chirped_ppln_efish_drift,
        simulate_integrated_quantum_circuits,
        simulate_quantum_fwm_bs_overcoupling,
    )
    from microring.general_eme_pml_yield import (
        CylindricalPMLBendConfig,
        FoundrySignoffYieldConfig,
        GeneralEMEConfig,
        simulate_cylindrical_pml_bend_leakage,
        simulate_foundry_signoff_mc_yield,
        simulate_general_eme_propagator,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)

        # 1. On-Chip Photonic NAF (8 Topologies + B1-B4 Energy) & Multi-Level PCM Kinetics/Drift
        naf = simulate_photonic_naf_suite(PhotonicNAFConfig(topology="T2_receiverless_pd_mrm", export_gds_path=str(tp / "naf.gds")))
        pcm = simulate_pcm_multilevel_suite(PCMMultilevelConfig(pcm_material="Sb2Se3", heater_arch="TiN_top"))
        assert naf["metrics"]["cascadable_fresh_supply"] is True and naf["metrics"]["f_3dB_GHz"] > 1.0
        assert naf["metrics"]["E_B4_wallplug_fJ"] > naf["metrics"]["E_B1_signal_fJ"] and Path(naf["gds_path"]).is_file()
        assert pcm["metrics"]["IL_pi_crystalline_dB"] < 0.01 and pcm["metrics"]["enob_after_drift_bits"] > 2.5

        # 2. Bilayer Heterogeneous ScAlN/Si EO+TO MRR & Suspended Piezo AOM-MZM
        bi = simulate_bilayer_eo_to_mrr(BilayerEOTOMRRConfig(upper_eo_material="ScAlN_20", polarization="TM0", export_gds_path=str(tp / "bi.gds")))
        aom = simulate_suspended_piezo_aom_mzm(SuspendedPiezoAOMConfig(piezo_material="ScAlN_30", acoustic_mode="S0_lamb", export_gds_path=str(tp / "aom.gds")))
        assert 1.85 < bi["metrics"]["n_eff"] < 2.15 and 0.30 < bi["metrics"]["eta_dielectric_screening"] < 0.70 and Path(bi["gds_path"]).is_file()
        assert aom["metrics"]["V_pi_L_V_cm"] < 0.08 and aom["metrics"]["k_t2_pct"] > 10.0 and Path(aom["gds_path"]).is_file()

        # 3. Exact 2D-RCWA Metasurface + Mid-IR Thermal Emitter / s-SNOM Polariton / THz RIM
        r2d = simulate_2d_rcwa_metasurface(RCWA2DMetasurfaceConfig(structure="si_pillar_array", nx_harm=2, ny_harm=2, num_wl=7, export_gds_path=str(tp / "meta2d.gds")))
        thm = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="thermal_emitter"))
        snm = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="ssnom_polariton"))
        thz = simulate_midir_thermal_polariton_thz(MidIRThermalPolaritonTHzConfig(mode="thz_rim", export_gds_path=str(tp / "thz_rim.gds")))
        assert r2d["metrics"]["lossless_unitarity_err"] < 1e-12 and Path(r2d["gds_path"]).is_file()
        assert thm["metrics"]["P_net_cooling_W_per_m2"] > 40.0
        assert snm["metrics"]["q1_fit_err_pct"] < 1.0
        assert thz["metrics"]["phase_span_deg"] > 200.0 and Path(thz["gds_path"]).is_file()

        # 4. Photonic Ising (CIM), Bayesian PBNN, Hardware-Aware PAT & Multilayer Hankel Thermal Green
        cim = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="coherent_ising_cim"))
        pbn = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="bayesian_pbnn"))
        pat = simulate_photonic_ising_bayesian(PhotonicIsingBayesianConfig(mode="hardware_aware_training"))
        tgr = simulate_multilayer_thermal_green_kernel(ThermalGreenKernelConfig())
        assert cim["metrics"]["ground_state_hit_rate_pct"] >= 80.0
        assert pbn["metrics"]["OOD_AUROC"] > 0.90
        assert pat["metrics"]["accuracy_recovery_gain_pp"] > 40.0
        assert tgr["metrics"]["time_gating_isolation_gain_dB"] > 2.5

        # 5. Quantum FWM-BS Overcoupling, Boson Sampling/CNOT/QFP/BHD, Chirped PPLN/EFISH/Drift
        fwm = simulate_quantum_fwm_bs_overcoupling(QuantumFWMBSOvercouplingConfig(core_material="4H-SiC"))
        bos = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="boson_sampling_gbs"))
        cnt = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="dual_rail_cnot_bell"))
        qfp = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="frequency_bin_qfp"))
        bhd = simulate_integrated_quantum_circuits(IntegratedQuantumCircuitConfig(mode="onchip_bhd_cv"))
        ppl = simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(mode="chirped_ppln", export_gds_path=str(tp / "ppln.gds")))
        efi = simulate_chirped_ppln_efish_drift(ChirpedPPLNEFISHDriftConfig(mode="photo_induced_efish"))
        assert fwm["metrics"]["overcoupling_gain_pct_pts"] > 3.0 and abs(fwm["metrics"]["C_quantum_SNR_opt"] - 1.0 / 3.0) < 0.02
        assert bos["metrics"]["TVD_quantum_vs_distinguishable"] > 0.15 and cnt["metrics"]["CHSH_S_parameter"] > 2.5
        assert qfp["metrics"]["gate_fidelity"] > 0.98 and bhd["metrics"]["detected_squeezing_dB"] > 2.5
        assert ppl["metrics"]["BW_expansion_ratio_x"] > 10.0 and Path(ppl["gds_path"]).is_file()
        assert efi["metrics"]["auto_QPM_period_um"] > 10.0

        # 6. General Bidirectional EME, Cylindrical SC-PML Bend/Thin-BOX & Foundry Sign-Off MC Yield
        eme = simulate_general_eme_propagator(GeneralEMEConfig(preset="spot_size_converter", num_segments=6, export_gds_path=str(tp / "eme.gds")))
        pml = simulate_cylindrical_pml_bend_leakage(CylindricalPMLBendConfig(fem_order=1))
        yld = simulate_foundry_signoff_mc_yield(FoundrySignoffYieldConfig(num_mc_dies=150))
        assert eme["metrics"]["T_fundamental"] > 0.95 and abs(eme["metrics"]["passivity_sum"] - 1.0) < 1e-4 and Path(eme["gds_path"]).is_file()
        assert pml["metrics"]["thin_BOX_0p6um_leak_dB_cm"] > 5.0 and pml["metrics"]["thick_BOX_2p5um_leak_dB_cm"] < 0.1
        assert 50.0 <= yld["metrics"]["chip_signoff_yield_pct"] <= 100.0

        # 7. Copilot EN/ZH Routing + ASGI HTTP (106 Live Modes) + 62-MCP Token-Minimal Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "run 2D-RCWA silicon metasurface at 1550 nm", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "rcwa_2d_metasurface"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "分析片上非线性激活 NAF 四边界能耗", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "photonic_naf_suite"

        async def _check_v320_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"photonic_naf_suite" in b0 and b"rcwa_2d_metasurface" in b0 and b"cylindrical_pml_bend_leakage" in b0
            for ak in ("photonic_naf_suite", "bilayer_eo_to_mrr", "general_eme_propagator", "foundry_signoff_mc_yield"):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d, f"Missing metrics for {ak}"

        asyncio.run(_check_v320_http())

    for tool_name, args in [
        ("microring_photonic_naf_pcm", {"mode": "naf"}),
        ("microring_bilayer_ferroelectric_aom", {"mode": "bilayer_mrr"}),
        ("microring_metasurface_2d_midir_thz", {"mode": "2d_rcwa", "nx_harm": 2, "ny_harm": 2, "n_wl": 5}),
        ("microring_ising_bayesian_thermal", {"mode": "thermal_green"}),
        ("microring_quantum_nonlinear_advanced", {"mode": "fwm_bs_overcoupling"}),
        ("microring_general_eme_pml_yield", {"mode": "general_eme", "n_segments": 6}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 920, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_v400_fdtd_3dbpm_metaline_2dgc_dfb_stress_fmcw_cpo_inv_eda_70mcp() -> None:
    """Test #39: Full v4.0.0 8-gap EDA/physics closure suite + 70-MCP + 121-UI + 30 EN/ZH Copilot intents."""
    from microring.fdtd_2d_timedomain import FDTD2DConfig, simulate_2d_fdtd_timedomain
    from microring.bpm_3d_interlayer import BPM3DConfig, simulate_3d_bpm_interlayer
    from microring.metaline_eodpnn_suite import (
        ComplexSlabEODPNNConfig, OnChipEOMetalineConfig,
        simulate_complex_slab_eodpnn, simulate_onchip_eo_metaline,
    )
    from microring.fiber_packaging_2dgc import (
        FAUPackagingLensConfig, FewModeFiberConfig, TwoDGratingCouplerConfig,
        simulate_2d_polarization_grating, simulate_fau_packaging_and_lenses, simulate_few_mode_fiber_lp_modes,
    )
    from microring.active_laser_apd_midir_link import (
        AvalanchePDConfig, DFBDBRLaserConfig, MidIRSensingLinkConfig,
        simulate_avalanche_photodiode, simulate_dfb_dbr_fp_laser, simulate_midir_qcl_sensing_link,
    )
    from microring.stress_fmcw_cpo_inv_eda import (
        CPOSystemCoDesignConfig, EDACompactModelConfig, FMCWLiDARConfig,
        RobustAdjointInverseConfig, ThermoMechStressOpticConfig,
        generate_eda_compact_models_and_scripts, simulate_cpo_system_codesign,
        simulate_fmcw_coherent_lidar, simulate_robust_adjoint_inverse_design,
        simulate_thermomech_stress_optic_fem,
    )

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        # 1. 2D Time-Domain Yee FDTD + Staggered CPML (Slab Unitarity & MMI + GDS)
        f_sl = simulate_2d_fdtd_timedomain(FDTD2DConfig(structure="slab_fresnel_bench"))
        assert f_sl["metrics"]["mean_abs_err_T_vs_Airy"] < 0.015 and f_sl["metrics"]["max_unitarity_err"] < 1e-3
        f_mmi = simulate_2d_fdtd_timedomain(FDTD2DConfig(structure="mmi_1x2_broadband", n_steps=1100, export_gds_path=str(tp / "mmi.gds")))
        assert f_mmi["metrics"]["T_at_center"] > 0.90 and Path(f_mmi["gds_path"]).is_file()

        # 2. 3D Wide-Angle Pade(1,1) Unitary BPM (Si->Si3N4 Escalator + 7-Core Bessel Lattice)
        b_esc = simulate_3d_bpm_interlayer(BPM3DConfig(mode="interlayer_escalator", export_gds_path=str(tp / "esc.gds")))
        assert b_esc["metrics"]["upper_mode_transfer_efficiency_pct"] > 92.0 and Path(b_esc["gds_path"]).is_file()
        b_lat = simulate_3d_bpm_interlayer(BPM3DConfig(mode="waveguide_lattice_3d"))
        assert b_lat["metrics"]["bessel_discrete_diffraction_corr"] > 0.995

        # 3. On-Chip EO-Metaline (Huygens & Zero-Chirp Twin-GT) & Complex-Weight Slab EO-DPNN
        ml_h = simulate_onchip_eo_metaline(OnChipEOMetalineConfig(architecture="huygens_dual_cavity"))
        ml_t = simulate_onchip_eo_metaline(OnChipEOMetalineConfig(architecture="balanced_mmi_twin_gt", export_gds_path=str(tp / "ml.gds")))
        assert ml_h["metrics"]["S11_back_reflection_dB"] < -20.0
        assert ml_t["metrics"]["S11_back_reflection_dB"] < -35.0 and ml_t["metrics"]["parasitic_phase_chirp_deg"] < 2.0 and Path(ml_t["gds_path"]).is_file()
        dpnn = simulate_complex_slab_eodpnn(ComplexSlabEODPNNConfig(train_steps=70))
        assert dpnn["metrics"]["complex_DPNN_test_acc_pct"] >= 85.0

        # 4. 2D-GC, 6-DOF FAU/Ball-Lens Packaging & Bessel LP_lm Few-Mode Fiber
        gc2 = simulate_2d_polarization_grating(TwoDGratingCouplerConfig(export_gds_path=str(tp / "gc2d.gds")))
        assert gc2["metrics"]["PDL_at_center_dB"] < 0.5 and gc2["metrics"]["PER_dB"] > 18.0 and Path(gc2["gds_path"]).is_file()
        fau = simulate_fau_packaging_and_lenses(FAUPackagingLensConfig())
        assert fau["metrics"]["lens_coupling_gain_dB"] > 4.0 and fau["metrics"]["fresnel_FP_ripple_dB"] < 0.05
        fmf = simulate_few_mode_fiber_lp_modes(FewModeFiberConfig())
        assert fmf["metrics"]["max_bessel_residual"] < 1e-13 and (fmf["metrics"]["LP01_launch_pct"] + fmf["metrics"]["HOM_excited_pct"]) <= 100.05

        # 5. Exact TMM QWS-DFB/FP Laser, McIntyre Ge/Si APD & Mid-IR QCL CO2 Sensing Link
        l_qws = simulate_dfb_dbr_fp_laser(DFBDBRLaserConfig(cavity_type="qws_dfb", export_gds_path=str(tp / "dfb.gds")))
        assert l_qws["metrics"]["SMSR_dB"] > 38.0 and l_qws["metrics"]["tmm_root_residual"] < 1e-9 and Path(l_qws["gds_path"]).is_file()
        apd = simulate_avalanche_photodiode(AvalanchePDConfig(platform="Ge_Si_SACM"))
        assert apd["metrics"]["APD_sensitivity_gain_dB"] > 6.0 and apd["metrics"]["optimal_gain_M_opt"] > 5.0
        mir = simulate_midir_qcl_sensing_link(MidIRSensingLinkConfig(analyte="CO2_4p26um"))
        assert mir["metrics"]["LOD_3sigma_ppb"] < 10.0 and mir["metrics"]["link_SNR_dB"] > 50.0

        # 6. Live 2D Plane-Strain Stress-Optic FEM, FMCW LiDAR, CPO Co-Design, 3-Corner Robust Inverse & EDA Compiler
        sfem = simulate_thermomech_stress_optic_fem(ThermoMechStressOpticConfig())
        assert 250.0 < sfem["metrics"]["core_sigma_xx_MPa"] < 450.0 and sfem["metrics"]["stress_birefringence_TE_minus_TM"] > 4e-4
        fmcw = simulate_fmcw_coherent_lidar(FMCWLiDARConfig())
        assert abs(fmcw["metrics"]["recovered_range_m"] - 100.0) < 1e-3 and abs(fmcw["metrics"]["recovered_velocity_mps"] - 12.5) < 1e-3
        cpo = simulate_cpo_system_codesign(CPOSystemCoDesignConfig())
        assert cpo["metrics"]["total_pJ_per_bit"] < 5.0 and cpo["metrics"]["energy_saving_vs_pluggable_x"] > 3.0
        rinv = simulate_robust_adjoint_inverse_design(RobustAdjointInverseConfig(n_iters=16, export_gds_path=str(tp / "rinv.gds")))
        assert rinv["metrics"]["final_worst_corner_FOM"] > 0.70 and Path(rinv["gds_path"]).is_file()
        eda = generate_eda_compact_models_and_scripts(EDACompactModelConfig(export_dir=str(tp / "eda")))
        assert eda["metrics"]["num_eda_targets_generated"] == 7 and len(eda["exported_files"]) == 8

        # 7. Copilot EN/ZH Routing + ASGI HTTP (121 Live Modes) + 70-MCP Token-Minimal Audit
        c_en = process_chat_turn(create_initial_session(lang="en"), "Run 2D plane-strain thermo-mechanical stress-optic FEM", gds_export_dir=tp)
        assert c_en["ui_view"] == "frontier" and c_en["frontier_result"]["analysis"] == "thermomech_stress_optic_fem"
        c_zh = process_chat_turn(create_initial_session(lang="zh"), "评估 3.2T 共封装光学海岸线带宽密度", gds_export_dir=tp, lang="zh")
        assert c_zh["ui_view"] == "frontier" and c_zh["frontier_result"]["analysis"] == "cpo_codesign"

        async def _check_v400_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0 and b"fdtd_2d_timedomain" in b0 and b"thermomech_stress_optic_fem" in b0 and b"eda_compact_compiler" in b0
            for ak in ("bpm_3d_interlayer", "onchip_eo_metaline", "dfb_dbr_laser", "thermomech_stress_optic_fem", "cpo_codesign", "eda_compact_compiler"):
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body={"analysis": ak})
                assert st == 200
                d = json.loads(body)
                assert "metrics" in d, f"Missing metrics for {ak}"

        asyncio.run(_check_v400_http())

    for tool_name, args in [
        ("microring_fdtd_2d_timedomain", {"structure": "mmi_1x2_broadband", "n_steps": 800}),
        ("microring_bpm_3d_interlayer", {"mode": "interlayer_escalator"}),
        ("microring_eo_metaline_dpnn", {"mode": "balanced_mmi_twin_gt"}),
        ("microring_fiber_packaging_2dgc", {"mode": "few_mode_fiber_lp"}),
        ("microring_laser_apd_midir_link", {"mode": "qws_dfb"}),
        ("microring_stress_optic_fem", {"core_material": "Si3N4"}),
        ("microring_fmcw_cpo_robust_inv", {"mode": "cpo_codesign"}),
        ("microring_eda_compact_compiler", {"device_name": "mrr_v4"}),
    ]:
        mcp_r = handle_mcp_request({"jsonrpc": "2.0", "id": 940, "method": "tools/call", "params": {"name": tool_name, "arguments": args}})
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP {tool_name} too verbose ({len(txt)} chars): {txt}"


def test_coherent_svd_beol_mesh_thermal_coupler_and_conv2d_enob() -> None:
    """Suite #40: Full-BEOL DRC/LVS Clements & U*Sigma*V^T SVD Mesh, SWG Delay Matching, 3D Hankel Thermal/Coupler Self-Cal & Optical Conv2D ENOB."""
    import gdstk
    import shutil
    import subprocess
    from microring import (
        BroadbandClementsBEOLConfig,
        MZIMeshCalibrationAuditConfig,
        MZIMeshConfig,
        OpticalConv2DReceiverConfig,
        SVDMatrixMultiplierConfig,
        extract_3d_electrical_lvs,
        get_foundry_pdk,
        run_gds_polygon_drc,
        simulate_broadband_beol_clements_mesh,
        simulate_mzi_mesh_thermal_and_coupler_calibration,
        simulate_mzi_unitary_mesh,
        simulate_optical_conv2d_receiver_benchmark,
        simulate_svd_optical_matrix_multiplier,
    )

    pdk_gsip = get_foundry_pdk("gsip_soi220")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)

        # 1. Full-BEOL 4x4 Clements Mesh + Edge-Row Delay Matching + SWG Broadband Spectrum
        clem_gds = tp / "clements_beol_4x4.gds"
        r_clem = simulate_broadband_beol_clements_mesh(
            BroadbandClementsBEOLConfig(mesh_size_n=4, export_gds_path=str(clem_gds))
        )
        mc = r_clem["metrics"]
        assert mc["drc_clean"] is True and mc["lvs_clean"] is True
        assert mc["lvs_heater_loops_verified"] == 16 and mc["num_BEOL_pads"] == 32
        assert mc["one_minus_fidelity_1550nm"] < 1e-6 and 0.2 < mc["insertion_loss_dB"] < 1.2
        assert mc["bw_F99_unmatched_edge_nm"] <= 3.0
        assert mc["bw_F99_delay_matched_DC_nm"] >= 12.0
        assert mc["bw_F99_delay_matched_SWG_nm"] >= 60.0
        assert mc["delay_matching_bw_gain_x"] >= 10.0

        # Verify legacy `simulate_mzi_unitary_mesh(..., architecture="clements")` also emits full-BEOL DRC/LVS-clean GDS
        legacy_gds = tp / "legacy_clements_4x4.gds"
        r_leg = simulate_mzi_unitary_mesh(MZIMeshConfig(architecture="clements", mesh_size_n=4, export_gds_path=str(legacy_gds)))
        assert Path(r_leg["gds_path"]).is_file()
        assert run_gds_polygon_drc(legacy_gds, pdk_gsip)["drc_clean"] is True
        lvs_leg = extract_3d_electrical_lvs(legacy_gds, pdk_gsip)
        assert lvs_leg["lvs_clean"] is True and lvs_leg["heater_loops_verified"] == 16

        # Fault-injection LVS check: bridge two adjacent M2 heater leads -> must detect short violation!
        shorted_gds = tp / "clements_shorted.gds"
        lib_sh = gdstk.read_gds(str(clem_gds))
        m2_ld = pdk_gsip["layers"]["metal2"][:2]
        lib_sh.top_level()[0].add(gdstk.rectangle((40.0, 20.0), (130.0, 28.0), layer=m2_ld[0], datatype=m2_ld[1]))
        lib_sh.write_gds(str(shorted_gds))
        lvs_bad = extract_3d_electrical_lvs(shorted_gds, pdk_gsip)
        assert lvs_bad["lvs_clean"] is False and len(lvs_bad["short_violations"]) >= 1

        # 2. Full-BEOL 4x4 `U * Sigma * V^T` Coherent SVD Matrix Multiplier + Ge Dump Terminators
        svd_gds = tp / "svd_multiplier_4x4.gds"
        r_svd = simulate_svd_optical_matrix_multiplier(
            SVDMatrixMultiplierConfig(mesh_size_n=4, matrix_preset="random_real", export_gds_path=str(svd_gds))
        )
        ms = r_svd["metrics"]
        assert ms["drc_clean"] is True and ms["lvs_clean"] is True
        assert ms["lvs_heater_loops_verified"] == 36 and ms["total_BEOL_pads"] == 72 and ms["ge_dump_terminators"] == 4
        assert ms["ideal_recipe_err"] < 1e-13
        assert ms["err_without_attenuator_phase_precomp"] > 0.20
        assert ms["err_stage2_joint_36heater_fit"] < 5e-4 and ms["fidelity_1550nm"] > 0.999999
        assert ms["bw_F99_nm"] >= 12.0

        r_svd_ill = simulate_svd_optical_matrix_multiplier(
            SVDMatrixMultiplierConfig(mesh_size_n=4, matrix_preset="ill_conditioned", min_singular_value=0.001)
        )
        mi = r_svd_ill["metrics"]
        assert mi["fidelity_1550nm"] > 0.99999
        assert 0.35 * mi["attenuator_sigma_floor"] < mi["err_stage2_joint_36heater_fit"] < 1.5 * mi["attenuator_sigma_floor"]

        # 3. 3D Hankel Multilayer (`36 x 16`) Substrate Thermal Crosstalk & Wafer Coupler Gap Self-Calibration
        r_cal = simulate_mzi_mesh_thermal_and_coupler_calibration(
            MZIMeshCalibrationAuditConfig(mesh_size_n=4, num_mc_trials=8)
        )
        mt = r_cal["metrics"]
        assert mt["num_waveguide_thermal_segments"] == 36 and mt["num_heaters"] == 16
        assert 0.2 < mt["max_neighbor_thermal_share_pct"] < 2.0
        assert mt["infidelity_naive_linear_H_inv"] > 2.0 * mt["infidelity_with_substrate_heat"]
        assert mt["linear_cal_power_penalty_mW"] > 20.0
        assert mt["infidelity_nonnegative_circuit_fit"] < 1e-5
        assert mt["miller_max_cross_transmission"] < 0.99
        assert mt["infidelity_sys_gap_recalibrated"] < 1e-6
        assert mt["mc_median_infidelity_recalibrated"] < 1e-5 and mt["mc_yield_F999_recalibrated_pct"] == 100.0

        # 4. Writer-Disjoint Zero-Leakage Coherent vs Square-Law PD Optical Conv2D + ENOB
        r_conv = simulate_optical_conv2d_receiver_benchmark(OpticalConv2DReceiverConfig(train_epochs=80))
        mv = r_conv["metrics"]
        assert mv["train_samples_writer_disjoint"] == 480 and mv["test_samples_writer_disjoint"] == 200
        assert mv["optical_coherent_noisy_acc_pct"] >= 88.0
        assert mv["optical_sign_lost_mismatched_PD_acc_pct"] <= 35.0
        assert mv["optical_hardware_matched_PD_noisy_acc_pct"] >= 88.0
        assert mv["hardware_matched_PD_recovery_gain_pp"] >= 55.0
        assert 5.0 <= mv["measured_MVM_ENOB_bits"] <= 7.8 and mv["analog_receiver_SNR_dB"] > 35.0

        # 5. Stage-12 Web UI JS Syntax + ASGI HTTP (`/api/frontier_physics`) + Token-Minimal MCP
        async def _check_svd_http() -> None:
            st0, b0 = await _asgi_request("GET", "/")
            assert st0 == 200 and b"121 Live Modes" in b0
            assert b"clements_beol_broadband" in b0 and b"svd_multiplier" in b0 and b"optical_conv2d_enob" in b0
            node_bin = shutil.which("node")
            if node_bin:
                html_txt = b0.decode("utf-8")
                s_idx = html_txt.rfind("<script>")
                e_idx = html_txt.rfind("</script>")
                assert s_idx > 0 and e_idx > s_idx
                js_path = tp / "ui_script_check.js"
                js_path.write_text(html_txt[s_idx + 8 : e_idx], encoding="utf-8")
                proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
                assert proc.returncode == 0, f"Frontend JS syntax error: {proc.stderr}"

            for payload_req, exp_an in [
                ({"analysis": "mzi_mesh", "architecture": "clements_beol_broadband", "mesh_size_n": 4, "export_gds": True}, "clements_beol_broadband"),
                ({"analysis": "mzi_mesh", "architecture": "svd_multiplier", "mesh_size_n": 4, "export_gds": True}, "svd_multiplier"),
                ({"analysis": "mzi_thermal_coupler_cal", "mesh_size_n": 4, "num_mc_trials": 4}, "mzi_thermal_coupler_cal"),
                ({"analysis": "optical_conv2d_enob", "train_epochs": 60}, "optical_conv2d_enob"),
            ]:
                st, body = await _asgi_request("POST", "/api/frontier_physics", json_body=payload_req)
                assert st == 200
                d = json.loads(body)
                assert d["analysis"] == exp_an and "metrics" in d
                if payload_req.get("export_gds"):
                    assert d.get("gds_download_url"), f"Missing gds_download_url for {exp_an}"

        asyncio.run(_check_svd_http())

    for an_mode in ("clements_beol_broadband", "svd_multiplier", "mzi_thermal_coupler_cal", "optical_conv2d_enob"):
        mcp_r = handle_mcp_request({
            "jsonrpc": "2.0", "id": 941, "method": "tools/call",
            "params": {"name": "microring_photonic_computing", "arguments": {"analysis": an_mode, "mesh_size_n": 4}},
        })
        assert mcp_r is not None and not mcp_r["result"]["isError"]
        txt = mcp_r["result"]["content"][0]["text"]
        assert len(txt) < 620, f"MCP microring_photonic_computing ({an_mode}) too verbose ({len(txt)} chars): {txt}"


def main() -> None:
    tests = [
        ("Materials & Hardware Probe", test_materials_and_hardware),
        ("Pure-BSD Conformal FEM (Zero GPL)", test_pure_bsd_fem_no_gpl),
        ("Waveguide Width & MRR Parameter Sweeps", test_width_and_mrr_sweeps),
        ("Bidirectional GDSII Round-Trip (4 Topologies + Array)", test_bidirectional_gds_roundtrip),
        ("Conversational Photonics Copilot (EN + ZH)", test_conversational_copilot_flow),
        ("Lab Spectrum CMT Split-Doublet Fitter", test_cmt_spectrum_fitter),
        ("HTTP ASGI Endpoints & GDS Upload/Download", test_http_endpoints_and_gds_upload),
        ("Token-Minimal Codex/Claude Agent CLI & MCP Server", test_agent_tools_and_mcp_minimal_tokens),
        ("Multi-Waveband Physics (Visible 532nm / O-Band 1310nm / Mid-IR 4.2um)", test_multiband_vis_1310_midir_and_warnings),
        ("Cleanroom Lithography Positive/Negative PR Dose & OPC Bias GDS", test_fabrication_dose_and_pr_tolerance),
        ("2D-FEM TO/EO/Si-PN Active Tuning, T/E/V/I Spectra & Lumerical INTERCONNECT", test_active_tuning_2d_fem_and_interconnect),
        ("Photonic IC Butt/2D-FDFD Grating Couplers & High-Q FDTD Convergence", test_io_couplers_and_high_q_fdtd_convergence),
        ("2D-FEM/EME Mach-Zehnder Interferometers (Y-Branch/DC/MMI), Modulators & INTERCONNECT", test_mzi_splitters_tuning_gds_and_interconnect),
        ("2D-FEM EOM RF Electrodes, Si PN Doping TCAD & Steady/Transient Thermal FEM", test_eom_electrode_pn_tcad_and_thermal),
        ("Foundry PDK Profiles, Polygon DRC (.lyrdb), 3D LVS & Native Cutline 2D-FEM", test_foundry_pdk_drc_lvs_and_cutline_solver),
        ("PRISM Physics-Closure Audit & Prediction-Gated Real-2D-FEM Optimizer", test_prism_closure_audit_and_real_fem_optimizer),
        ("Multi-Channel WDM Ring Link, Eye Diagram, PI Heater Locking & Process Corners", test_wdm_link_eye_thermal_locking_and_foundry_corners),
        ("Nonlinear Photonics & LLE Microcombs (D_int, DKS/Raman/TPA, FWM-BS, SHG, Bistability, Payne-Lacey)", test_nonlinear_lle_fwm_shg_bistability_and_scattering),
        ("Advanced MRR Topologies (CROW/SCISSOR, Euler, Sensor/Athermal, TD-CMT, MZI-MRR, Molecule/EP)", test_advanced_mrr_crow_euler_sensor_tdcmt_mzi_molecule),
        ("Quantum SFWM Photon-Pair Source (JSA Purity/Squeezing) & Active Gain MRR Lasers", test_quantum_sfwm_and_active_mrr_laser),
        ("SWG Ring, Photonic Crystal Ring (PhCR), Piezo SAW/Lamb & 2D Solid-Mechanics SBS", test_swg_phcr_and_piezo_saw_sbs),
        ("Nanoantenna/Metasurface TCMT (MIM/Fano/SEIRA/EP) & Stage-12 Frontier Integration", test_nanoantenna_tcmt_and_frontier_stage12_integration),
        ("Ge-on-Si Waveguide Photodetector, O-E-O Neuron, PSR Rotator & PBS/MDM Couplers", test_photodetector_oeo_and_polarization_mdm),
        ("Non-Volatile PCM MRR & SET/RESET Thermal Pulse FEM + PNN Weight Bank & Clements/Reck Mesh", test_pcm_photonics_and_pnn_computing),
        ("Waveguide Bragg Gratings (WBG), Rowland-Circle AWG & Native Schur PIC Circuit Netlist", test_wbg_awg_and_pic_circuit_netlist),
        ("2D-FDFD Adjoint Inverse Shape Optimizer & v3.11 Full-Stack HTTP/Copilot/35-MCP Integration", test_adjoint_inverse_design_and_v311_fullstack_integration),
        ("MRR Exceptional Point Suite (Chiral EP2, Fab-Immune ES, EP3/EP4, Anti-PT, Encircling & Petermann)", test_mrr_exceptional_point_suite_and_petermann_audit),
        ("Live 1D/2D OPA LiDAR & 2D ASM Slab Rowland FPR / Trainable PDDNN", test_opa_lidar_and_slab_diffractive_live_physics),
        ("Live GeSi/InP EAM, Traveling-Wave SOA/EDWA & Single-Pass GNLSE/PPLN", test_eam_soa_and_single_pass_gnlse_ppln),
        ("Live 2D-FDFD MMI Crossing, Taper, Auto-Router, Ce:YIG Isolator, MEMS & 35-MCP Integration", test_crossings_router_isolator_mems_and_v312_fullstack),
        ("Live HFSS-Class EOM RF Packaging ABCD, 100G-224G NRZ/PAM4 Eye/BER/TDECQ/FFE & 36-MCP", test_eom_rf_packaging_eye_ber_tdecq_and_36mcp),
        ("All 10 Remaining MRR Applications (Vernier/SIL/RFOG, MWP, EO-Comb/SFD, Kerr SSB/OPO, OAM, Optomech/Topo, PRC/Switch/NP/DCS) & 41-MCP", test_all_10_mrr_applications_and_41mcp),
        ("v3.15 Lab Inversion, Universal 2D FDFD, MPW Floorplan/Optical LVS, Cryo SNSPD/III-V/Quantum & 45-MCP + UI Exports", test_v315_lab_inversion_fdfd_mpw_lvs_cryo_snspd_iiiv_and_45mcp),
        ("v3.16 RAMZI Suite (Linearized SFDR3/Box IIR/PAM4) & Multi-MRR (5 Topos/CRIT-EIT/3R Vernier/WDM/Disorder) & 47-MCP", test_v316_ramzi_suite_and_multi_mrr_47mcp),
        ("v3.17 RAMZI/Multi-MRR EOM (TCAD/PM-SSB/CROW/SFDR5/IQ-QAM) & Coupled-Cavity Nonlinear (2F-LLE/CROW-NL/Dichroic/AMX/Diode) & 49-MCP", test_v317_ramzi_multi_mrr_eom_and_coupled_nonlinear_49mcp),
        ("v3.18 Multi-Mechanism Comb (Chi2/EO-Kerr/PhCR/SIL/Raman-SBS/MLL), Octave Pulley/OFD & 9-Platform Benchmark & 51-MCP", test_v318_multi_mechanism_comb_and_engineering_51mcp),
        ("v3.19 SWG/Trapezoidal-MRR, 1D/2D PhC, Slot/Au-HPW, RCWA/Metalens, Sagnac/Codegen, Coherent, TD-PIC & DML & 56-MCP", test_v319_swg_phc_slot_rcwa_coherent_td_dml_56mcp),
        ("v3.20 NAF/PCM, Bilayer/Piezo-AOM, 2D-RCWA/Mid-IR/THz, CIM/PBNN/PAT/Thermal, Quantum/PPLN, EME/PML/Yield & 62-MCP", test_v320_naf_pcm_bilayer_2drcwa_ising_quantum_eme_pml_yield_62mcp),
        ("v4.0.0 2D-FDTD, 3D-BPM, EO-Metaline/DPNN, 2D-GC/FAU/LP_lm, DFB/APD/Mid-IR, Stress-FEM, FMCW/CPO/Robust-Inv, EDA & 70-MCP", test_v400_fdtd_3dbpm_metaline_2dgc_dfb_stress_fmcw_cpo_inv_eda_70mcp),
        ("Coherent BEOL Clements/SVD Mesh, SWG Delay Matching, 3D Hankel Thermal/Coupler Self-Cal & Optical Conv2D ENOB", test_coherent_svd_beol_mesh_thermal_coupler_and_conv2d_enob),
    ]
    if len(sys.argv) > 1:
        toks = [t.strip().lower() for t in sys.argv[1].split(",") if t.strip()]
        tests = [(lbl, fn) for lbl, fn in tests if any(tk in lbl.lower() or tk in fn.__name__.lower() for tk in toks)]
    print("=" * 72)
    print("Running MicroRing Studio v4.0.0 Full Verification Suite")
    print("=" * 72)
    for label, fn in tests:
        print(f"[RUN ] {label} ...", flush=True)
        fn()
        print(f"[PASS] {label}")
    print("=" * 72)
    print(f"ALL {len(tests)}/{len(tests)} TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
