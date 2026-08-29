---
title: Technical Escalation Procedure
document_type: procedure
category: escalation
version: v1
status: current
last_updated: 2026-05-01
audience: internal
---

# Technical Escalation Procedure (Internal — Support Agents)

## 1. Confirm It's a Genuine Technical Bug

Rule out user error and known configuration issues using the Troubleshooting Guide first. Only
escalate to Tier 3 (Engineering) if the issue appears to be a genuine product defect.

## 2. Required Diagnostic Information

Before escalating, collect: workspace ID, affected feature, steps to reproduce, timestamp(s) of
occurrence, and any relevant error codes (e.g. SSO certificate errors, webhook failure codes).

## 3. Severity Classification

- **Sev-1**: service-wide outage or data-loss risk — page on-call engineering immediately.
- **Sev-2**: feature broken for one workspace, no data loss — standard Tier 3 queue.
- **Sev-3**: minor/cosmetic issue — batched into the next engineering sprint review.

## 4. SLA Tracking

Enterprise Sev-1 issues follow the 1-hour response SLA in the Escalation Policy. Track the
escalation timestamp in the ticket so SLA compliance can be audited.

## 5. Closing the Loop

Once engineering resolves the issue, the original Tier 1/Tier 2 agent — not engineering —
notifies the customer and closes the ticket.
