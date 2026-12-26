# Cybersecurity & SOC Operations Reference

## Telemetry: Zeek, Suricata & Wazuh
- **Zeek (NSM):** Passive protocol analyzer; key logs: `conn.log` (`uid`, 5-tuple, `conn_state` SF/S0/REJ), `dns.log`, `http.log`, `ssl.log` (JA3/SNI), `files.log` (MD5/SHA1). Enable JSON via `LogAscii::use_json=T`; manage with `zeekctl deploy|status`.
- **Suricata (IDS/IPS):** Signature engine writing `eve.json` (alerts, flows, DNS, TLS, HTTP). Rule syntax: `alert tcp $EXTERNAL_NET any -> $HOME_NET 443 (msg:"..."; content:"..."; pcre:"/.../"; sid:1000001; rev:1;)`. Validate `suricata -T`; reload `suricatasc -c reload-rules`.
- **Wazuh (HIDS/XDR):** Agent (`ossec.conf`) -> Manager (`analysisd`) -> Indexer. Covers FIM (`syscheck`), SCA, rootcheck, Windows Events (`4624` logon, `4625` fail, `4688` proc, Sysmon `1/3/10/11`). Custom rules in `local_rules.xml` (`level` 0–15; `>=12` critical); active-response blocks IPs.

## MITRE ATT&CK Tactics (Key Techniques)
- **Initial Access & Execution:** Phishing (`T1566`), Public Exploit (`T1190`), Valid Accounts (`T1078`); Command/Scripting (`T1059` PS/Bash), WMI (`T1047`), Scheduled Task/Job (`T1053`).
- **Persistence & PrivEsc:** Registry Run Keys (`T1547`), Systemd/Win Services (`T1543`), Create Account (`T1136`); Token Manipulation (`T1134`), Abuse Elevation (`T1548` sudo/UAC).
- **Defense Evasion & Cred Access:** Masquerading (`T1036`), Process Injection (`T1055`), Clear Logs (`T1070`), Signed Binary Proxy (`T1218`); LSASS/OS Dump (`T1003`), Kerberoasting (`T1558`), Brute Force (`T1110`).
- **Discovery, Lateral & Exfil/Impact:** Net/AD Enum (`T1087`, `T1018`, `T1046`); RDP/SMB/WinRM (`T1021`); Archive (`T1560`), Exfil over C2/Web (`T1041`, `T1567`); Data Encrypted (`T1486`).

## PII Detection: Microsoft Presidio + spaCy
- **Pipeline:** `AnalyzerEngine` runs recognizers (NER + regex + checksums + context words); `AnonymizerEngine` applies `replace`, `redact`, `mask`, `hash`, or `encrypt`.
- **spaCy NLP:** `NlpEngineProvider` (`en_core_web_sm`/`trf`) extracts `PERSON`, `ORG`, `GPE`, `DATE_TIME`; add `PatternRecognizer` for custom IDs/secrets (`CREDIT_CARD`, `IN_PAN`, `IN_AADHAAR`, API tokens) with context score boost (`0.0–1.0`).
- **SOC/DLP Usage:** Scan HTTP/SMTP/DB egress -> filter by confidence (`>=0.6`) & allowlists -> emit structured findings (`entity_type`, `score`, `span`) to SIEM for data-leak alerting.

## Elastic / SIEM Triage
- **KQL Queries:** `event.outcome: "failure" and source.ip: *` (brute force); `process.name: ("powershell.exe" or "pwsh.exe") and process.command_line: (*-enc* or *IEX* or *bypass*)`; `dns.rcode_name: "NXDOMAIN"` (DGA/C2 beaconing).
- **Correlation Keys:** Pivot across `source.ip`, `destination.ip`, `user.name`, `host.name`, `process.entity_id`, `process.parent.name`, `file.hash.sha256`, Zeek `uid`, and Suricata `flow_id`.
- **Triage Workflow:** 1) Validate alert & asset criticality -> 2) Check baseline/false positives (scanners, admin crons) -> 3) Reconstruct timeline (process tree + network flow) -> 4) Scope blast radius -> 5) Contain (isolate host, revoke token, block IOC).

## Kali Linux Essentials
- **Recon & Web:** `nmap -sC -sV -p- -T4 <ip>` (TCP), `nmap -sU --top-ports 50 <ip>` (UDP); `ffuf -u http://<ip>/FUZZ -w <wl> -mc 200,301,403`; `enum4linux-ng -A <ip>` (SMB/AD); `burpsuite` (`127.0.0.1:8080`), `sqlmap -u "<url>" --batch`.
- **Packet Capture:** `tcpdump -i eth0 -nn -w cap.pcap 'host <ip> and not port 22'`; `tshark -r cap.pcap -Y "http.request || dns || tls.handshake.type==1" -T fields -e ip.src -e dns.qry.name`.
- **Auth, Post-Ex & Pivoting:** `hydra -l <user> -P <wl> ssh://<ip>`, `hashcat -m 1000 hashes.txt rockyou.txt` (NTLM), `impacket-secretsdump` / `impacket-psexec`, `nc -lvnp 4444`, `ssh -D 1080 user@pivot` / `chisel` (SOCKS).
