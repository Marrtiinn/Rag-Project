---
title: Troubleshooting Guide
document_type: troubleshooting
category: troubleshooting
version: v1
status: current
last_updated: 2026-05-01
---

# Troubleshooting Guide

## Login Issues

**Symptom: Forgot-password email never arrives.** Check spam/junk folder first. The reset link
expires after 60 minutes — request a new one if it's expired. If it still doesn't arrive after
10 minutes, the email may be blocked by the company's mail server; ask an Admin to check the
workspace's allowlisted sender domains.

**Symptom: "Invalid credentials" despite a correct password.** Caps Lock or a stale saved
password in the browser is the most common cause. Clear the browser's autofill for the login
page and retype the password manually.

**Symptom: SSO login fails with a certificate error (Enterprise only).** This usually means the
SAML certificate on the customer's identity provider has expired. Escalate to Tier 2 with the
SSO error code from the login screen.

## Payment Failure

**Symptom: Card declined at checkout or renewal.** Confirm the card hasn't expired and has
sufficient funds. Per the Payment Policy, CloudDesk automatically retries on day 1, 3, and 7
after a failed charge — the customer does not need to do anything if they expect the issue to
resolve itself (e.g. funds arriving). To retry immediately, update the payment method in Account
Settings > Billing > Payment Method.

**Symptom: Payment succeeded but account still shows "Past Due."** This is usually a sync delay
of a few minutes. If it persists beyond 1 hour, escalate to Tier 2 with the payment confirmation
ID.

## Account Locked

**Symptom: "Too many failed login attempts."** After 5 failed login attempts, the account locks
for 30 minutes automatically. An Admin can also unlock a user manually from Account Settings >
Users > Unlock. If the lock is due to a suspected security issue (not just failed passwords),
follow the Account Recovery Procedure instead of a simple unlock.

## Connection Issues

**Symptom: API requests timing out.** Check the customer's outbound firewall — CloudDesk's API
requires outbound HTTPS to `api.clouddesk.example` to be allowlisted. Confirm they haven't
exceeded their plan's API rate limit (1,000 req/hr on Professional; unlimited on Enterprise).

**Symptom: Webhook events not arriving.** Verify the webhook endpoint returns a 2xx response
within 5 seconds — CloudDesk retries a failed webhook delivery 3 times, then disables it and
notifies the workspace Admin by email.

## Subscription Issues

**Symptom: Plan upgrade not reflecting new limits.** Upgrades should apply immediately; if the
UI still shows old limits after a few minutes, have the customer log out and back in to refresh
their session, or clear the browser cache.

**Symptom: Seat count doesn't match number of billed users.** This can happen if a seat was
removed but the billing cycle hasn't renewed yet — per the Account Policy, removed seats stay
active (and billed) until the end of the current cycle.
