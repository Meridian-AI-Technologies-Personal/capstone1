---
id: IT-03
title: VPN Setup and Troubleshooting (Meridian Connect)
domain: IT
topic: remote-access
owner: IT Network Team
last_updated: 2026-10-01
source: "synthetic (LLM-authored) following the capstone brief's VPN guide prompt (supported clients, per-OS installation, common errors, escalation); themes from Console-AI/IT-helpdesk-synthetic-tickets (VPN and RemoteWork categories)"
---

# VPN Setup and Troubleshooting (Meridian Connect)

Meridian's VPN client is **Meridian Connect**. You need it to reach internal systems (code repositories, shared drives, the finance portal) when you are not on the office network. Email, Teams and the people portal work without VPN.

## Supported clients and requirements

| Client | Platform | How you get it |
|---|---|---|
| Meridian Connect Desktop 4.2 or later | Windows 10 and 11 (64-bit) | Software Center |
| Meridian Connect Desktop 4.2 or later | macOS 13 (Ventura) and later, Intel and Apple silicon | Software Center |
| Meridian Connect CLI 4.2 or later | Ubuntu 22.04 and later | Internal package repository |

- Only **company-managed devices** can connect. Personal laptops, tablets and phones are blocked, because they cannot be checked for disk encryption and security updates.
- You need an active Meridian ID, MFA set up, and an internet connection of at least 2 Mbps.
- Company laptops already include Meridian Connect. Follow the steps below only if it is missing or you need to reinstall it.

## Installing on Windows

1. Open **Software Center** from the Start menu.
2. Search for **Meridian Connect** and click **Install**. You do not need administrator rights.
3. When the install finishes, click **Open**. If Windows asks to allow a network adapter, click **Yes**.
4. Pin Meridian Connect to the taskbar so you can find it quickly.

## Installing on macOS

1. Open **Software Center** from the Applications folder and install **Meridian Connect**.
2. The first time you open it, macOS asks to add a network extension. Open **System Settings, Privacy and Security**, find the message about Meridian Connect and click **Allow**, then enter your Mac password.
3. If the VPN configuration prompt appears, click **Allow** again.
4. On Apple silicon Macs, restart the Mac once if the extension shows as "waiting for approval".

## Installing on Linux (Ubuntu)

1. Add the internal repository key and source:
   `curl -fsSL https://repo.meridian.example.com/key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/meridian.gpg`
   `echo "deb [signed-by=/usr/share/keyrings/meridian.gpg] https://repo.meridian.example.com/apt stable main" | sudo tee /etc/apt/sources.list.d/meridian.list`
2. Install: `sudo apt update && sudo apt install meridianconnect`.
3. Sign in: `meridianconnect login` (it prints a link and a code to complete Meridian ID and MFA in your browser).
4. Connect with `meridianconnect up`, check with `meridianconnect status`, and disconnect with `meridianconnect down`.

## Connecting (Windows and macOS)

1. Open Meridian Connect from the Start menu (Windows) or the menu bar (macOS).
2. Select the gateway **India-Bengaluru**, or **Auto** to use the nearest gateway.
3. Sign in with your Meridian ID.
4. Approve the MFA prompt on your authenticator app.
5. Wait for the status to show **Connected**. A green lock icon appears.

Only traffic for internal systems goes through the VPN (split tunnel). Normal web browsing uses your own connection.

## Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| Authentication failed | Expired password or wrong MFA code | Reset the password at the self-service portal, and check your phone clock is set to automatic |
| MFA prompt never arrives | Phone notifications off, or the authenticator app was reinstalled | Open the authenticator app and type the 6-digit code, or re-enrol MFA at https://mfa.meridian.example.com |
| Connection timed out | Home router blocks UDP port 51820 | Switch to **TCP fallback** under Settings, Protocol |
| Certificate expired | Device certificate older than 365 days | Run **Renew certificate** in Meridian Connect settings, or restart the laptop on the office network |
| Connected but cannot reach internal sites | DNS cache or split-tunnel issue | Disconnect, flush DNS (`ipconfig /flushdns` on Windows, `sudo dscacheutil -flushcache` on macOS), reconnect |
| Frequent disconnects | Weak Wi-Fi or power-saving settings | Use a wired or 5 GHz connection and disable battery saver while connected |
| "Device not compliant" | Disk encryption off or updates overdue | Install pending operating system updates, restart, then reconnect |
| Slow after connecting | Distant gateway selected | Choose **India-Bengaluru** instead of a far gateway |

## Escalation

If the steps above do not work, call the IT Service Desk on extension 2020 (Monday to Friday, 8:00 to 20:00 IST) or raise a ticket at https://helpdesk.meridian.example.com. Include your Meridian Connect version, operating system, the exact error text, the time of the failure and what you already tried. For a suspected security problem, such as an unexpected MFA prompt you did not start, press 1 on extension 2020 for the 24x7 security line.

## Frequently asked questions

### How do I connect to the VPN?
Open Meridian Connect, pick the India-Bengaluru gateway, sign in with your Meridian ID and approve the MFA prompt. When the green lock shows Connected you can reach internal systems.

### Where do I get the VPN client?
It comes preinstalled on company laptops. If it is missing, install Meridian Connect from Software Center. Linux users install the meridianconnect package from the internal repository.

### How do I install Meridian Connect on Windows?
Open Software Center, search for Meridian Connect and click Install. You do not need administrator rights. If Windows asks to allow a network adapter, click Yes.

### How do I install Meridian Connect on a Mac?
Install it from Software Center, then open System Settings, Privacy and Security and click Allow for the Meridian Connect network extension. On Apple silicon Macs, restart once if the extension shows as waiting for approval.

### How do I install the VPN on Linux?
Add the internal apt repository and key, run sudo apt install meridianconnect, then sign in with meridianconnect login and connect with meridianconnect up. Ubuntu 22.04 or later is supported.

### Which operating systems are supported?
Windows 10 and 11 (64-bit), macOS 13 and later (Intel and Apple silicon) and Ubuntu 22.04 and later, all with Meridian Connect 4.2 or later.

### I get "Connection timed out" from home.
Your home router may block UDP port 51820. In Meridian Connect go to Settings, Protocol and switch to TCP fallback.

### Can I use the VPN on my personal laptop or phone?
No. Only company-managed devices can connect, because personal devices cannot be checked for disk encryption and security updates.

### Do I need the VPN to read email?
No. Email, Teams and the people portal work without VPN. You need it for internal tools such as code repositories and shared drives.

### Does the VPN slow down my normal web browsing?
No. Only traffic for internal systems goes through the VPN. Normal web browsing uses your own internet connection.

### The VPN says authentication failed but my password works elsewhere. What should I check?
Check that your MFA code is current, because a wrong phone clock is the usual cause, so set date and time to automatic. Also check your password has not expired at https://passwords.meridian.example.com. If you recently changed your password, lock your laptop and sign in again so the cached credential updates, then reconnect.

### I am connected but cannot open the finance portal or the shared drive. What do I try?
First confirm Meridian Connect shows Connected. Then disconnect, flush the DNS cache (ipconfig /flushdns on Windows or sudo dscacheutil -flushcache on macOS) and reconnect. If it still fails, check you have access to that system, because VPN access does not grant access to applications, and raise an Access request if you do not.

### My VPN keeps disconnecting every few minutes. How do I fix it?
Move to a wired or 5 GHz Wi-Fi connection, turn off battery saver while connected, and switch to TCP fallback in Settings, Protocol if your router drops UDP. If it continues, raise a ticket with your version, operating system and the times it drops.

### What should I include when I contact IT about a VPN problem?
Your Meridian Connect version, your operating system, the exact error text, the time it happened and what you have already tried. Call extension 2020 or raise a ticket at https://helpdesk.meridian.example.com.

### What does "device not compliant" mean?
The VPN checks that your laptop has disk encryption on and security updates installed. Install pending operating system updates, restart and reconnect.
