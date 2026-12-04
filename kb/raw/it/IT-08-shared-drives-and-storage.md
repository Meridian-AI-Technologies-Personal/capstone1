---
id: IT-08
title: Shared Drives, Cloud Storage and Quotas
domain: IT
topic: storage
owner: IT Infrastructure
last_updated: 2026-10-01
source: "synthetic (LLM-authored); themes from Kaggle IT service ticket data (Storage topic group) and Console-AI network drive tickets"
---

# Shared Drives, Cloud Storage and Quotas

## Where to store files

| Location | Use for | Quota | Backed up |
|---|---|---|---|
| **OneDrive** | Your personal work files | 1 TB | Yes, with 30-day recycle bin |
| **Team shared drive** (SharePoint or the S: drive) | Files shared across your team | Set per team | Yes, daily |
| **Laptop local disk** | Temporary files only | n/a | **No** |

Do not store customer data, source code secrets or personal data on USB drives or personal cloud services such as personal Google Drive.

## Requesting access to a team shared drive

1. Raise an Access request at https://helpdesk.meridian.example.com, naming the drive or folder.
2. The folder owner (usually the team lead) approves.
3. IT adds you to the access group, normally within 2 working days.

## Mapping the S: drive

If the S: drive does not appear on your Windows laptop, connect to the office network or Meridian Connect VPN, then open File Explorer, **This PC**, **Map network drive**, choose S: and enter `\\files.meridian.example.com\shared`. On macOS use **Go, Connect to Server** with `smb://files.meridian.example.com/shared`.

## Quota and deleted files

- When OneDrive reaches 90 percent you receive a warning. To free space, delete large files or move old projects to the team archive.
- Deleted files stay in the recycle bin for 30 days. IT can recover files from backup for up to **90 days** if you raise a request.
- Need more storage for a project? Raise a request with the business reason. A larger team quota is approved by the department head.

## Frequently asked questions

### How do I get access to the marketing or finance shared drive?
Raise an Access request at https://helpdesk.meridian.example.com naming the drive. The folder owner approves and IT grants it within about 2 working days.

### The S: drive is missing. How do I map it?
Connect to the office network or VPN, then use Map network drive with `\\files.meridian.example.com\shared`. On Mac use Connect to Server with `smb://files.meridian.example.com/shared`.

### I deleted a file by mistake. Can it be recovered?
Check the recycle bin, which keeps files for 30 days. IT can restore from backup for up to 90 days if you raise a request.

### How much OneDrive storage do I get?
1 TB per employee.

### Can I store work files on a USB stick or personal Google Drive?
No. Use OneDrive or the team shared drive.
