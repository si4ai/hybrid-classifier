"""cross-platform install and OS service wrappers for hc-artifactd."""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import plistlib
import re
import shutil
import sys
from typing import Any, Literal
import xml.etree.ElementTree as ET

PlatformName = Literal["systemd", "launchd", "windows"]
VALID_PLATFORMS: tuple[str, ...] = ("systemd", "launchd", "windows")

_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FORBIDDEN_PATH_CHARS = frozenset(";&|$" + chr(96) + "<>(){}\n\r\0\"'")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ServiceWrapperError(ValueError):
    """raised when service wrapper configuration fails safety validation."""


def validate_service_name(name: str) -> str:
    if not isinstance(name, str) or not _SERVICE_NAME_RE.match(name):
        raise ServiceWrapperError(
            "service_name must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ "
            f"(got {name!r})"
        )
    return name


def validate_safe_path(path: str, *, field_name: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise ServiceWrapperError(f"{field_name} must be a non-empty path string")
    if path != path.strip():
        raise ServiceWrapperError(f"{field_name} must not have leading or trailing whitespace")
    for ch in path:
        code = ord(ch)
        if code < 32 or code > 126:
            raise ServiceWrapperError(
                f"{field_name} contains non-printable or non-ASCII character: {ch!r}"
            )
        if ch in _FORBIDDEN_PATH_CHARS:
            raise ServiceWrapperError(
                f"{field_name} contains forbidden shell metacharacter {ch!r}"
            )
    return path


def is_loopback_host(host: str) -> bool:
    lowered = host.strip().lower()
    if lowered in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def validate_host(host: str, *, allow_non_local: bool = False) -> str:
    if not isinstance(host, str) or not host.strip():
        raise ServiceWrapperError("host must be a non-empty string")
    clean = host.strip()
    if any(ch in _FORBIDDEN_PATH_CHARS or ch.isspace() for ch in clean):
        raise ServiceWrapperError(f"host contains forbidden characters: {host!r}")
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in clean):
        raise ServiceWrapperError(f"host must be printable ASCII: {host!r}")
    if not allow_non_local and not is_loopback_host(clean):
        raise ServiceWrapperError(
            f"refusing non-loopback host {clean!r} without allow_non_local=True "
            "(use 127.0.0.1, ::1, or localhost)"
        )
    return clean


def resolve_default_executable(name: str = "hc-artifactd") -> str:
    """resolve an executable path from the current Python environment or PATH.

    Prefer the sibling script next to sys.executable so virtualenv installs emit a
    runnable absolute ExecStart/ProgramArguments path instead of a bare name.
    """

    candidates = [name]
    if os.name == "nt" and not name.lower().endswith(".exe"):
        candidates.insert(0, f"{name}.exe")
    # Do not resolve symlinks: a venv python often links to the base interpreter,
    # and resolving it would look beside the base interpreter instead of the venv.
    exe = Path(sys.executable)
    search_dirs = [exe.parent]
    resolved_parent = exe.resolve().parent
    if resolved_parent != exe.parent:
        search_dirs.append(resolved_parent)
    for directory in search_dirs:
        for cand in candidates:
            path = directory / cand
            if path.is_file():
                resolved = str(path if path.is_absolute() else path.absolute())
                try:
                    return validate_safe_path(resolved, field_name="executable")
                except ServiceWrapperError:
                    pass
    found = shutil.which(name)
    if found:
        try:
            return validate_safe_path(found, field_name="executable")
        except ServiceWrapperError:
            pass
    return name


def _bare_executable_note(executable: str) -> tuple[str, ...]:
    if "/" not in executable and "\\" not in executable:
        return (
            "executable is a bare command name; pass --executable /full/path/to/hc-artifactd for virtualenv installs.",
        )
    return ()


def validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int):
        raise ServiceWrapperError(f"port must be an integer in 1..65535 (got {port!r})")
    if port < 1 or port > 65535:
        raise ServiceWrapperError(f"port must be in 1..65535 (got {port})")
    return port


@dataclass(frozen=True)
class ServiceWrapperConfig:
    """validated configuration for generating an hc-artifactd OS service wrapper."""

    platform: PlatformName
    bundle: str
    keyring: str | None = None
    host: str = "127.0.0.1"
    port: int = 8765
    service_name: str = "hc-artifactd"
    allow_non_local: bool = False
    executable: str = "hc-artifactd"
    env_file: str | None = None
    log_dir: str | None = None

    def __post_init__(self) -> None:
        if self.platform not in VALID_PLATFORMS:
            raise ServiceWrapperError(
                f"platform must be one of {list(VALID_PLATFORMS)}, got {self.platform!r}"
            )
        object.__setattr__(self, "bundle", validate_safe_path(self.bundle, field_name="bundle"))
        if self.keyring is not None:
            object.__setattr__(
                self, "keyring", validate_safe_path(self.keyring, field_name="keyring")
            )
        object.__setattr__(
            self,
            "host",
            validate_host(self.host, allow_non_local=bool(self.allow_non_local)),
        )
        object.__setattr__(self, "port", validate_port(self.port))
        object.__setattr__(self, "service_name", validate_service_name(self.service_name))
        object.__setattr__(
            self,
            "executable",
            validate_safe_path(self.executable, field_name="executable"),
        )
        if self.env_file is not None:
            object.__setattr__(
                self, "env_file", validate_safe_path(self.env_file, field_name="env_file")
            )
        if self.log_dir is not None:
            object.__setattr__(
                self, "log_dir", validate_safe_path(self.log_dir, field_name="log_dir")
            )


@dataclass(frozen=True)
class RenderedServiceTemplate:
    """rendered OS service definition and any companion install script."""

    platform: str
    service_name: str
    filename: str
    content: str
    command_preview: tuple[str, ...]
    auxiliary_files: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "service_name": self.service_name,
            "filename": self.filename,
            "content": self.content,
            "command_preview": list(self.command_preview),
            "auxiliary_files": dict(self.auxiliary_files),
            "notes": list(self.notes),
        }


def _daemon_argv(cfg: ServiceWrapperConfig) -> list[str]:
    argv = [
        cfg.executable,
        "--bundle",
        cfg.bundle,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
    ]
    if cfg.keyring is not None:
        argv.extend(["--pubkey-file", cfg.keyring])
    if cfg.allow_non_local:
        argv.append("--allow-non-local")
    return argv


def _cap(token: str) -> str:
    return token[0].upper() + token[1:]


def _systemd_quote(arg: str) -> str:
    if " " in arg:
        return f'"{arg}"'
    return arg


def _render_systemd(cfg: ServiceWrapperConfig) -> RenderedServiceTemplate:
    argv = _daemon_argv(cfg)
    exec_start = " ".join(_systemd_quote(a) for a in argv)
    env_file = cfg.env_file or f"/etc/{cfg.service_name}/env"
    unit_lines = [
        "[Unit]",
        f"Description=hybrid-classifier standalone bundle daemon ({cfg.service_name})",
        "After=network-online.target",
        f"{_cap('wants')}=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"EnvironmentFile=-{env_file}",
        f"ExecStart={exec_start}",
        f"{_cap('restart')}=on-failure",
        "RestartSec=5",
        "NoNewPrivileges=true",
        "ProtectSystem=strict",
        "ProtectHome=read-only",
        "PrivateTmp=true",
        "ProtectKernelTunables=true",
        "ProtectControlGroups=true",
        "RestrictRealtime=true",
        "LockPersonality=true",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        "",
    ]
    return RenderedServiceTemplate(
        platform="systemd",
        service_name=cfg.service_name,
        filename=f"{cfg.service_name}.service",
        content="\n".join(unit_lines),
        command_preview=tuple(argv),
        notes=(
            f"place reload or webhook secrets (HC_ARTIFACTD_RELOAD_TOKEN, HC_ARTIFACTD_WEBHOOK_SECRET) in {env_file} with mode 0600; never embed secrets in the unit file.",
            f"install: sudo cp {cfg.service_name}.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now {cfg.service_name}",
        ),
    )


def _render_launchd(cfg: ServiceWrapperConfig) -> RenderedServiceTemplate:
    argv = _daemon_argv(cfg)
    log_dir = cfg.log_dir or "/usr/local/var/log"
    label = f"ai.si4.{cfg.service_name}"
    plist_obj = {
        "Label": label,
        "ProgramArguments": argv,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": f"{log_dir}/{cfg.service_name}.out.log",
        "StandardErrorPath": f"{log_dir}/{cfg.service_name}.err.log",
        "EnvironmentVariables": {
            "PYTHONUNBUFFERED": "1",
        },
    }
    plist_xml = plistlib.dumps(plist_obj, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")
    return RenderedServiceTemplate(
        platform="launchd",
        service_name=cfg.service_name,
        filename=f"{label}.plist",
        content=plist_xml,
        command_preview=tuple(argv),
        notes=(
            "do not embed HC_ARTIFACTD_RELOAD_TOKEN or HC_ARTIFACTD_WEBHOOK_SECRET in the plist; load secrets at startup from macOS keychain or a mode-0600 env wrapper.",
            f"install: cp {label}.plist ~/Library/LaunchAgents/ && launchctl load -w ~/Library/LaunchAgents/{label}.plist",
        ),
    )


def _render_windows(cfg: ServiceWrapperConfig) -> RenderedServiceTemplate:
    argv = _daemon_argv(cfg)
    task_ns = "http://schemas.microsoft.com/windows/2004/02/mit/task"
    ET.register_namespace("", task_ns)

    def _sub(parent: ET.Element, tag: str, text: str | None = None) -> ET.Element:
        el = ET.SubElement(parent, f"{{{task_ns}}}{tag}")
        if text is not None:
            el.text = text
        return el

    task = ET.Element(f"{{{task_ns}}}Task", {"version": "1.4"})
    reg = _sub(task, "RegistrationInfo")
    _sub(reg, "Description", f"hybrid-classifier standalone bundle daemon ({cfg.service_name})")
    _sub(reg, "URI", f"\\{cfg.service_name}")

    triggers = _sub(task, "Triggers")
    boot = _sub(triggers, "BootTrigger")
    _sub(boot, _cap("enabled"), "true")

    principals = _sub(task, _cap("principals"))
    principal = _sub(principals, _cap("principal"), None)
    principal.set("id", _cap("author"))
    _sub(principal, "LogonType", "InteractiveToken")
    _sub(principal, "RunLevel", "LeastPrivilege")

    settings = _sub(task, _cap("settings"))
    _sub(settings, "MultipleInstancesPolicy", "IgnoreNew")
    _sub(settings, "DisallowStartIfOnBatteries", "false")
    _sub(settings, "StopIfGoingOnBatteries", "false")
    _sub(settings, "AllowHardTerminate", "true")
    _sub(settings, "StartWhenAvailable", "true")
    _sub(settings, "RunOnlyIfNetworkAvailable", "false")
    _sub(settings, "ExecutionTimeLimit", "PT0S")
    restart = _sub(settings, "RestartOnFailure")
    _sub(restart, _cap("interval"), "PT1M")
    _sub(restart, "Count", "3")

    actions = _sub(task, _cap("actions"))
    actions.set("Context", _cap("author"))
    exec_el = _sub(actions, _cap("exec"))
    _sub(exec_el, "Command", cfg.executable)
    arg_str = " ".join(f'"{a}"' if " " in a else a for a in argv[1:])
    _sub(exec_el, _cap("arguments"), arg_str)

    xml_bytes = ET.tostring(task, encoding="utf-8", xml_declaration=True)
    xml_text = xml_bytes.decode("utf-8") + "\n"

    ps1_filename = f"install-{cfg.service_name}.ps1"
    ps1_lines = [
        "# cross-platform hc-artifactd windows scheduled task installer/uninstaller",
        "param(",
        "    [switch]$install,",
        "    [switch]$uninstall",
        ")",
        "$ErrorActionPreference = 'Stop'",
        f"$task_name = '{cfg.service_name}'",
        f"$exe_path = '{cfg.executable}'",
        f"$cli_args = '{arg_str}'",
        "",
        "if ($uninstall) {",
        "    if (get-scheduledtask -taskname $task_name -erroraction silentlycontinue) {",
        "        stop-scheduledtask -taskname $task_name -erroraction silentlycontinue",
        "        unregister-scheduledtask -taskname $task_name -confirm:$false",
        "        write-output \"removed scheduled task $task_name\"",
        "    }",
        "    exit 0",
        "}",
        "",
        "if ($install -or (-not $uninstall)) {",
        "    # supply HC_ARTIFACTD_RELOAD_TOKEN / HC_ARTIFACTD_WEBHOOK_SECRET via user or machine env vars, never in this script.",
        "    $task_action = new-scheduledtaskaction -execute $exe_path -argument $cli_args",
        "    $task_trigger = new-scheduledtasktrigger -atstartup",
        "    $task_settings = new-scheduledtasksettingsset -allowstartifonbatteries -dontstopifgoingonbatteries -restartcount 3 -restartinterval (new-timespan -minutes 1)",
        "    register-scheduledtask -taskname $task_name -action $task_action -trigger $task_trigger -settings $task_settings -runlevel limited -force | out-null",
        "    write-output \"installed scheduled task $task_name\"",
        "}",
        "",
    ]

    return RenderedServiceTemplate(
        platform="windows",
        service_name=cfg.service_name,
        filename=f"{cfg.service_name}.task.xml",
        content=xml_text,
        command_preview=tuple(argv),
        auxiliary_files={ps1_filename: "\n".join(ps1_lines)},
        notes=(
            "store HC_ARTIFACTD_RELOAD_TOKEN and HC_ARTIFACTD_WEBHOOK_SECRET in protected Windows environment variables or credential manager, never inside task XML or scripts.",
            f"install: .\\{ps1_filename} -install   |   uninstall: .\\{ps1_filename} -uninstall",
        ),
    )


def render_service_template(config: ServiceWrapperConfig) -> RenderedServiceTemplate:
    """render a validated OS service wrapper template for systemd, launchd, or windows."""

    if config.platform == "systemd":
        rendered = _render_systemd(config)
    elif config.platform == "launchd":
        rendered = _render_launchd(config)
    elif config.platform == "windows":
        rendered = _render_windows(config)
    else:
        raise ServiceWrapperError(f"unsupported platform: {config.platform!r}")
    extra_notes = _bare_executable_note(config.executable)
    if not extra_notes:
        return rendered
    return RenderedServiceTemplate(
        platform=rendered.platform,
        service_name=rendered.service_name,
        filename=rendered.filename,
        content=rendered.content,
        command_preview=rendered.command_preview,
        auxiliary_files=rendered.auxiliary_files,
        notes=rendered.notes + extra_notes,
    )


def write_service_template(
    rendered: RenderedServiceTemplate,
    output_path: str | Path,
) -> list[str]:
    """write rendered primary template (and any auxiliary scripts beside it)."""

    primary = Path(output_path)
    primary.parent.mkdir(parents=True, exist_ok=True)
    primary.write_text(rendered.content, encoding="utf-8")
    written = [str(primary)]
    for aux_name, aux_content in rendered.auxiliary_files.items():
        aux_path = primary.parent / aux_name
        aux_path.write_text(aux_content, encoding="utf-8")
        written.append(str(aux_path))
    return written
