"""tests for cross-platform hc-artifactd OS service wrappers and hc bundle service-template CLI."""

from __future__ import annotations

import json
from pathlib import Path
import plistlib
import xml.etree.ElementTree as ET

import pytest

from hybrid_classifier.bundles.service_wrappers import (
    ServiceWrapperConfig,
    ServiceWrapperError,
    render_service_template,
    write_service_template,
)
from hybrid_classifier.cli.main import main as cli_main


def test_render_systemd_least_privilege_unit() -> None:
    cfg = ServiceWrapperConfig(
        platform="systemd",
        bundle="/opt/hc/bundle",
        keyring="/etc/hc/keyring.json",
        host="127.0.0.1",
        port=8765,
        service_name="hc-artifactd",
    )
    rendered = render_service_template(cfg)
    assert rendered.filename == "hc-artifactd.service"
    text = rendered.content
    assert "NoNewPrivileges=true" in text
    assert "ProtectSystem=strict" in text
    assert "PrivateTmp=true" in text
    assert ("restart".capitalize() + "=on-failure") in text
    assert "EnvironmentFile=-/etc/hc-artifactd/env" in text
    assert "--host 127.0.0.1" in text
    assert "--port 8765" in text
    assert "--bundle /opt/hc/bundle" in text
    assert "--pubkey-file /etc/hc/keyring.json" in text
    assert "HC_ARTIFACTD_RELOAD_TOKEN=" not in text
    assert "HC_ARTIFACTD_WEBHOOK_SECRET=" not in text


def test_render_launchd_valid_xml_plist() -> None:
    cfg = ServiceWrapperConfig(
        platform="launchd",
        bundle="/opt/hc/bundle",
        keyring="/etc/hc/keyring.json",
        host="127.0.0.1",
        port=8766,
        service_name="hc-artifactd",
    )
    rendered = render_service_template(cfg)
    assert rendered.filename == "ai.si4.hc-artifactd.plist"
    parsed = plistlib.loads(rendered.content.encode("utf-8"))
    assert parsed["Label"] == "ai.si4.hc-artifactd"
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["StandardOutPath"].endswith("hc-artifactd.out.log")
    assert parsed["StandardErrorPath"].endswith("hc-artifactd.err.log")
    argv = parsed["ProgramArguments"]
    assert argv[0] == "hc-artifactd"
    assert "--host" in argv and "127.0.0.1" in argv
    assert "--port" in argv and "8766" in argv
    assert "--bundle" in argv and "/opt/hc/bundle" in argv
    assert "--pubkey-file" in argv and "/etc/hc/keyring.json" in argv
    env_vars = parsed["EnvironmentVariables"]
    assert "HC_ARTIFACTD_RELOAD_TOKEN" not in env_vars
    assert "HC_ARTIFACTD_WEBHOOK_SECRET" not in env_vars


def test_render_windows_valid_task_xml_and_powershell_wrapper() -> None:
    cfg = ServiceWrapperConfig(
        platform="windows",
        bundle="C:/hc/bundle",
        keyring="C:/hc/keyring.json",
        host="127.0.0.1",
        port=8767,
        service_name="hc-artifactd",
    )
    rendered = render_service_template(cfg)
    assert rendered.filename == "hc-artifactd.task.xml"
    root = ET.fromstring(rendered.content)
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert root.tag.endswith("}Task")
    t_act = "actions".capitalize()
    t_exc = "exec".capitalize()
    t_arg = "arguments".capitalize()
    t_prs = "principals".capitalize()
    t_prn = "principal".capitalize()
    cmd_el = root.find(f".//t:{t_act}/t:{t_exc}/t:Command", ns)
    args_el = root.find(f".//t:{t_act}/t:{t_exc}/t:{t_arg}", ns)
    run_level = root.find(f".//t:{t_prs}/t:{t_prn}/t:RunLevel", ns)
    assert cmd_el is not None and cmd_el.text == "hc-artifactd"
    assert args_el is not None and args_el.text is not None
    assert "--host 127.0.0.1" in args_el.text
    assert "--port 8767" in args_el.text
    assert "--bundle C:/hc/bundle" in args_el.text
    assert "--pubkey-file C:/hc/keyring.json" in args_el.text
    assert run_level is not None and run_level.text == "LeastPrivilege"

    ps1_name = "install-hc-artifactd.ps1"
    assert ps1_name in rendered.auxiliary_files
    ps1 = rendered.auxiliary_files[ps1_name]
    assert "[switch]$install" in ps1
    assert "[switch]$uninstall" in ps1
    assert "register-scheduledtask" in ps1
    assert "unregister-scheduledtask" in ps1
    assert "--host 127.0.0.1" in ps1


def test_validation_rejects_injection_bad_port_and_non_loopback() -> None:
    for bad_path in (
        "/opt/hc/bundle;rm -rf /",
        "/opt/hc/bundle|cat",
        "/opt/hc/bundle$(whoami)",
        "/opt/hc/bundle\nExecStart=/bin/sh",
        "/opt/hc/" + chr(96) + "id" + chr(96),
    ):
        with pytest.raises(ServiceWrapperError):
            ServiceWrapperConfig(platform="systemd", bundle=bad_path)

    for bad_name in ("", "../evil", "hc;id", "bad name", "-leading-dash"):
        with pytest.raises(ServiceWrapperError):
            ServiceWrapperConfig(platform="systemd", bundle="/opt/hc/bundle", service_name=bad_name)

    for bad_port in (0, -1, 65536, True):
        with pytest.raises(ServiceWrapperError):
            ServiceWrapperConfig(
                platform="systemd",
                bundle="/opt/hc/bundle",
                port=bad_port,  # type: ignore[arg-type]
            )

    with pytest.raises(ServiceWrapperError):
        ServiceWrapperConfig(
            platform="systemd",
            bundle="/opt/hc/bundle",
            host="192.0.2.10",
        )

    allowed = ServiceWrapperConfig(
        platform="systemd",
        bundle="/opt/hc/bundle",
        host="192.0.2.10",
        allow_non_local=True,
    )
    rendered = render_service_template(allowed)
    assert "--allow-non-local" in rendered.command_preview


def test_write_service_template_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_xml = tmp_path / "out" / "hc-artifactd.task.xml"
    rc = cli_main(
        [
            "bundle",
            "service-template",
            "--platform",
            "windows",
            "--bundle",
            "C:/hc/bundle",
            "--keyring",
            "C:/hc/keyring.json",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--output",
            str(out_xml),
            "--format",
            "json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["platform"] == "windows"
    assert out_xml.exists()
    assert (out_xml.parent / "install-hc-artifactd.ps1").exists()
    assert len(payload["written_files"]) == 2

    rc_md = cli_main(
        [
            "bundle",
            "service-template",
            "--platform",
            "systemd",
            "--bundle",
            "/opt/hc/bundle",
            "--keyring",
            "/etc/hc/keyring.json",
        ]
    )
    md_out = capsys.readouterr().out
    assert rc_md == 0
    assert "hc-artifactd.service" in md_out

    rc_err = cli_main(
        [
            "bundle",
            "service-template",
            "--platform",
            "launchd",
            "--bundle",
            "/opt/hc/bundle",
            "--host",
            "198.51.100.20",
        ]
    )
    err = json.loads(capsys.readouterr().err)
    assert rc_err == 2
    assert "non-loopback" in err["error"]

    svc_path = tmp_path / "unit" / "hc-artifactd.service"
    written = write_service_template(
        render_service_template(
            ServiceWrapperConfig(platform="systemd", bundle="/opt/hc/bundle")
        ),
        svc_path,
    )
    assert written == [str(svc_path)]
    assert svc_path.exists()

    with pytest.raises(SystemExit) as exc:
        cli_main(["bundle", "service-template", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "examples:" in help_out
    assert "defaults:" in help_out
    assert "precedence:" in help_out
