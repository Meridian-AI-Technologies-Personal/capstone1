---
id: IT-02
title: Multi-Factor Authentication (MFA) Setup and Recovery
domain: IT
topic: security-authentication
owner: IT Security
last_updated: 2026-10-01
source: "synthetic (LLM-authored); themes from Console-AI/IT-helpdesk-synthetic-tickets (MFA setup and authentication failures)"
---

# Multi-Factor Authentication (MFA) Setup and Recovery

MFA is mandatory for every Meridian employee and contractor. It protects email, VPN, the people portal and all cloud applications.

## Supported methods

- **Authenticator app (recommended):** Microsoft Authenticator or Google Authenticator on your phone.
- **SMS code:** allowed only as a temporary fallback, for up to 7 days.
- **Hardware security key:** issued to system administrators and finance approvers.

## Setting up MFA

1. Install an authenticator app from the Apple App Store or Google Play.
2. On your laptop, open https://mfa.meridian.example.com and sign in with your Meridian ID.
3. Choose **Add authenticator app** and scan the QR code with the app.
4. Enter the 6-digit code to confirm.
5. Download and store your 10 single-use **backup codes** in a safe place (a password manager, not a text file on your desktop).

New joiners must complete MFA setup on day one before they can use email or VPN.

## Changing your phone

Before you retire the old phone, open https://mfa.meridian.example.com, remove the old device and add the new one. If the old phone is already gone, use a backup code to sign in, then register the new device.

## Lost phone or no backup codes

Call the IT Service Desk on extension 2020 or raise a request at https://helpdesk.meridian.example.com. After identity verification (employee ID plus manager confirmation), IT resets your MFA within one working hour so you can enrol again. If you think the lost phone may be in someone else's hands, say so, because IT will also revoke your active sessions.

## Frequently asked questions

### How do I set up MFA?
Install Microsoft Authenticator or Google Authenticator, then go to https://mfa.meridian.example.com, choose Add authenticator app and scan the QR code. Save your 10 backup codes.

### I got a new phone. How do I move MFA over?
While you still have the old phone, sign in at https://mfa.meridian.example.com, remove the old device and add the new one. If the old phone is gone, use a backup code to sign in first.

### I lost my phone and my backup codes. Can I still log in?
Call IT on extension 2020. After identity verification your MFA is reset within one working hour and you can enrol again.

### My MFA code keeps being rejected.
The most common cause is the phone's clock. Turn on automatic date and time in your phone settings and try again. If it still fails, call extension 2020.

### Is SMS allowed for MFA?
Only as a temporary fallback for up to 7 days. Switch to an authenticator app.
