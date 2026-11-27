"""
src/ingest.py – Synthetic data generation + loader for external CSV / JSON / Markdown.

Usage (from CLI):
    python -m src.cli ingest [--tickets N] [--docs] [--file PATH]
"""

from __future__ import annotations

import csv
import json
import logging
import random
import re
import string
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.db import get_engine
from src.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CATEGORIES = ["billing", "technical", "shipping", "returns", "account", "general"]
PRIORITIES = ["low", "medium", "high", "critical"]
STATUSES = ["open", "in_progress", "waiting_customer", "resolved", "closed"]

PRIORITY_WEIGHTS = [0.3, 0.45, 0.18, 0.07]
STATUS_WEIGHTS   = [0.15, 0.20, 0.10, 0.35, 0.20]

AGENTS = [
    ("AGT001", "Alice Johnson"),
    ("AGT002", "Bob Martinez"),
    ("AGT003", "Carol Chen"),
    ("AGT004", "David Kim"),
    ("AGT005", "Eva Patel"),
]

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael",
    "Linda", "William", "Barbara", "David", "Susan", "Richard", "Jessica",
    "Joseph", "Sarah", "Thomas", "Karen", "Charles", "Nancy",
]
LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
]

SUBJECTS_BY_CATEGORY: dict[str, list[str]] = {
    "billing":   [
        "Incorrect charge on my invoice",
        "Double billed for subscription",
        "Request for refund on cancelled order",
        "Unable to update payment method",
        "Unexpected renewal charge",
    ],
    "technical": [
        "App crashes on startup",
        "Login page not loading",
        "Data sync issue between devices",
        "API returning 500 errors",
        "Cannot export report as PDF",
    ],
    "shipping":  [
        "Package delayed beyond estimated date",
        "Wrong item received",
        "Package marked delivered but not received",
        "Need to change shipping address",
        "Expedited shipping not applied",
    ],
    "returns":   [
        "Return label not working",
        "Refund not received after 10 days",
        "Return window expired – exception request",
        "Damaged item return request",
        "Exchange request for wrong size",
    ],
    "account":   [
        "Cannot reset password",
        "Account locked after failed login attempts",
        "Need to update email address",
        "Two-factor authentication not working",
        "Account merged incorrectly",
    ],
    "general":   [
        "Question about subscription tiers",
        "Request for product documentation",
        "Partnership inquiry",
        "General feedback about the service",
        "How to cancel subscription",
    ],
}

DESCRIPTIONS_BY_CATEGORY: dict[str, list[str]] = {
    "billing": [
        "I noticed a charge of $49.99 on my credit card that I did not authorise. "
        "My order was cancelled two weeks ago and I still see the charge.",
        "My account was billed twice for the same subscription this month. "
        "Please investigate and refund the duplicate charge.",
    ],
    "technical": [
        "Every time I open the mobile app it crashes within 5 seconds. "
        "I have tried reinstalling but the problem persists. iOS 17.4.",
        "Our integration keeps receiving HTTP 500 from the /api/v2/data endpoint. "
        "This started yesterday around 14:00 UTC.",
    ],
    "shipping": [
        "My order (#ORD-98123) was supposed to arrive by Monday but it is now Thursday "
        "and tracking still shows 'in transit'.",
        "I received the wrong colour variant. My order was for blue but I received red.",
    ],
    "returns": [
        "The return label generated from my account portal returns a 404 error when "
        "I try to print it.",
        "I requested a return 12 days ago and the refund has not appeared on my statement.",
    ],
    "account": [
        "I requested a password reset email 3 times but I have not received anything. "
        "I checked my spam folder.",
        "My account was locked after 3 failed attempts. I need urgent access.",
    ],
    "general": [
        "Could you please send me the full documentation for the Enterprise tier features?",
        "I would like to provide feedback about the new dashboard – the navigation is confusing.",
    ],
}


def _rand_id(prefix: str, length: int = 8) -> str:
    return prefix + "".join(random.choices(string.digits, k=length))


def _rand_datetime(days_back: int = 90) -> datetime:
    now = datetime.now(timezone.utc)
    offset = random.uniform(0, days_back * 24 * 3600)
    return now - timedelta(seconds=offset)


def generate_tickets(n: int = 500) -> list[dict[str, Any]]:
    """Generate *n* realistic synthetic support tickets."""
    tickets: list[dict[str, Any]] = []
    for i in range(n):
        category = random.choice(CATEGORIES)
        priority = random.choices(PRIORITIES, weights=PRIORITY_WEIGHTS)[0]
        status   = random.choices(STATUSES,   weights=STATUS_WEIGHTS)[0]
        agent    = random.choice(AGENTS)
        fname    = random.choice(FIRST_NAMES)
        lname    = random.choice(LAST_NAMES)

        created_at = _rand_datetime(90)

        # First response time (within SLA response window mostly)
        sla_resp_hours = {"low": 24, "medium": 8, "high": 4, "critical": 1}[priority]
        resp_offset = random.expovariate(1 / (sla_resp_hours * 0.8))
        first_response_at = created_at + timedelta(hours=min(resp_offset, sla_resp_hours * 3))

        # Resolution
        resolved_at = None
        resolution_time_hours = None
        if status in ("resolved", "closed"):
            sla_res_hours = {"low": 168, "medium": 72, "high": 24, "critical": 8}[priority]
            res_offset = random.expovariate(1 / (sla_res_hours * 0.7))
            resolved_at = created_at + timedelta(hours=max(resp_offset + 0.5, res_offset))
            resolution_time_hours = round(
                (resolved_at - created_at).total_seconds() / 3600, 2
            )

        csat_score = None
        if status in ("resolved", "closed") and random.random() < 0.6:
            # Skew toward higher scores
            csat_score = random.choices([1, 2, 3, 4, 5], weights=[5, 8, 15, 35, 37])[0]

        subject = random.choice(SUBJECTS_BY_CATEGORY[category])
        description = random.choice(DESCRIPTIONS_BY_CATEGORY[category])

        tickets.append({
            "ticket_id":            f"TKT-{i + 1:06d}",
            "customer_id":          _rand_id("CUST"),
            "customer_name":        f"{fname} {lname}",
            "customer_email":       f"{fname.lower()}.{lname.lower()}@example.com",
            "category":             category,
            "priority":             priority,
            "status":               status,
            "subject":              subject,
            "description":          description,
            "agent_id":             agent[0],
            "agent_name":           agent[1],
            "created_at":           created_at.isoformat(),
            "updated_at":           (resolved_at or created_at).isoformat(),
            "resolved_at":          resolved_at.isoformat() if resolved_at else None,
            "first_response_at":    first_response_at.isoformat(),
            "resolution_time_hours": resolution_time_hours,
            "csat_score":           csat_score,
            "tags":                 [],
        })
    return tickets


# ---------------------------------------------------------------------------
# FAQ / Policy documents
# ---------------------------------------------------------------------------
FAQ_DOCS: list[dict[str, str]] = [
    {
        "source": "faq_billing.md",
        "doc_type": "faq",
        "title": "Billing FAQ",
        "content": """# Billing FAQ

## How do I request a refund?
To request a refund, navigate to **Account → Orders**, select the order, and click
**Request Refund**. Refunds are processed within 5–10 business days to the original
payment method.

## Why was I charged twice?
Duplicate charges sometimes occur during payment retries. If you see two identical
charges on your statement, please contact support with both transaction IDs. We will
investigate and reverse the duplicate within 48 hours.

## How do I update my payment method?
Go to **Account → Billing → Payment Methods** and click **Add Payment Method**.
You can set a new card as the default and remove old ones.

## Can I get an invoice?
Yes. Navigate to **Account → Billing → Invoice History** and click **Download PDF**
next to any transaction.

## What is your subscription cancellation policy?
You may cancel at any time. Your subscription remains active until the end of the
current billing period. No prorated refunds are issued for partial months.
""",
    },
    {
        "source": "faq_technical.md",
        "doc_type": "faq",
        "title": "Technical FAQ",
        "content": """# Technical Support FAQ

## The app keeps crashing – what should I do?
1. Force-quit the app and reopen it.
2. Check for updates in the App Store / Google Play.
3. Clear the app cache: **Settings → App → Clear Cache**.
4. Reinstall if the issue persists.
5. If none of the above works, contact support with your device model and OS version.

## I cannot log in – what should I do?
- Ensure Caps Lock is off.
- Use **Forgot Password** to reset your credentials.
- Check that cookies and JavaScript are enabled in your browser.
- Try a different browser or incognito mode.

## API returning 500 errors
Check the [Status Page](https://status.example.com) first. If there is no active incident,
provide your request payload, endpoint URL, and timestamp to our developer support team.

## How do I enable two-factor authentication?
Navigate to **Account → Security → Two-Factor Authentication** and follow the setup wizard.
We support authenticator apps (TOTP) and SMS.
""",
    },
    {
        "source": "shipping_policy.md",
        "doc_type": "policy",
        "title": "Shipping Policy",
        "content": """# Shipping Policy

## Processing Times
Orders are processed within 1–2 business days (excluding weekends and public holidays).
Expedited orders placed before 12:00 noon local time are processed the same day.

## Delivery Estimates
| Shipping Method | Estimated Delivery |
|---|---|
| Standard | 5–7 business days |
| Expedited | 2–3 business days |
| Overnight | Next business day |

## Tracking
A tracking number is emailed once the order ships. Use the carrier's website or our
**Order Tracker** at account.example.com/track.

## Address Changes
Address changes must be requested within 1 hour of placing the order. After that,
the order enters fulfilment and cannot be redirected.

## Lost or Stolen Packages
If your tracking shows **Delivered** but you have not received the package, wait 24 hours
(carriers sometimes mark packages early). If still missing, contact support with your
order number and we will file a carrier claim on your behalf.
""",
    },
    {
        "source": "returns_policy.md",
        "doc_type": "policy",
        "title": "Returns & Refunds Policy",
        "content": """# Returns & Refunds Policy

## Return Window
Items may be returned within **30 days** of delivery for a full refund or exchange.
After 30 days, returns are accepted for store credit only within 60 days.

## Condition Requirements
- Items must be unused and in original packaging.
- Damaged or used items cannot be returned unless defective.

## How to Initiate a Return
1. Go to **Account → Orders** and select the order.
2. Click **Return / Exchange**.
3. Choose the item(s) and reason.
4. Print the prepaid return label (valid for 14 days).
5. Drop the package at any authorised carrier location.

## Refund Timeline
- **Inspection:** 1–3 business days after we receive the item.
- **Refund processing:** 5–10 business days to your original payment method.

## Non-Returnable Items
Digital products, gift cards, and customised/personalised items are non-returnable.

## Defective Items
Contact support within 7 days of delivery for a free replacement or full refund
regardless of the standard return window.
""",
    },
    {
        "source": "account_policy.md",
        "doc_type": "policy",
        "title": "Account & Security Policy",
        "content": """# Account & Security Policy

## Password Requirements
Passwords must be at least 12 characters and include uppercase, lowercase, a digit,
and a special character. Passwords expire every 365 days.

## Account Lockout
After **5 consecutive failed login attempts**, the account is locked for 30 minutes.
Agents can unlock accounts immediately upon identity verification.

## Two-Factor Authentication
2FA is optional but strongly recommended. Supported methods: TOTP authenticator apps,
SMS (carrier rates may apply), and hardware security keys (FIDO2/WebAuthn).

## Data Privacy & GDPR
Customers may request a full data export or account deletion at any time by contacting
privacy@example.com. Requests are fulfilled within 30 days in compliance with GDPR.

## Account Sharing
Account credentials must not be shared. Each user requires a separate account.
Violation may result in account suspension.
""",
    },
]


# ---------------------------------------------------------------------------
# DB loaders
# ---------------------------------------------------------------------------

def load_tickets_to_db(tickets: list[dict[str, Any]]) -> int:
    """Insert tickets into support_tickets; skip duplicates."""
    engine = get_engine()
    inserted = 0
    with engine.begin() as conn:
        for t in tickets:
            result = conn.execute(
                text("""
                    INSERT INTO support_tickets (
                        ticket_id, customer_id, customer_name, customer_email,
                        category, priority, status, subject, description,
                        agent_id, agent_name, created_at, updated_at,
                        resolved_at, first_response_at, resolution_time_hours,
                        csat_score
                    ) VALUES (
                        :ticket_id, :customer_id, :customer_name, :customer_email,
                        :category, :priority, :status, :subject, :description,
                        :agent_id, :agent_name, :created_at, :updated_at,
                        :resolved_at, :first_response_at, :resolution_time_hours,
                        :csat_score
                    )
                    ON CONFLICT (ticket_id) DO NOTHING
                """),
                {
                    "ticket_id":             t["ticket_id"],
                    "customer_id":           t["customer_id"],
                    "customer_name":         t["customer_name"],
                    "customer_email":        t["customer_email"],
                    "category":              t["category"],
                    "priority":              t["priority"],
                    "status":                t["status"],
                    "subject":               t["subject"],
                    "description":           t["description"],
                    "agent_id":              t.get("agent_id"),
                    "agent_name":            t.get("agent_name"),
                    "created_at":            t.get("created_at"),
                    "updated_at":            t.get("updated_at"),
                    "resolved_at":           t.get("resolved_at"),
                    "first_response_at":     t.get("first_response_at"),
                    "resolution_time_hours": t.get("resolution_time_hours"),
                    "csat_score":            t.get("csat_score"),
                },
            )
            inserted += result.rowcount
    logger.info("Inserted %d tickets (skipped duplicates)", inserted)
    return inserted


def load_docs_to_db(docs: list[dict[str, str]]) -> int:
    """Insert FAQ/policy docs as raw text rows (embedding filled by rag.py)."""
    engine = get_engine()
    inserted = 0
    with engine.begin() as conn:
        for doc in docs:
            result = conn.execute(
                text("""
                    INSERT INTO policy_chunks
                        (source, doc_type, title, chunk_index, content)
                    VALUES (:source, :doc_type, :title, :chunk_index, :content)
                """),
                {
                    "source":      doc["source"],
                    "doc_type":    doc.get("doc_type", "policy"),
                    "title":       doc.get("title"),
                    "chunk_index": 0,
                    "content":     doc["content"],
                },
            )
            inserted += result.rowcount
    logger.info("Inserted %d raw doc rows", inserted)
    return inserted


# ---------------------------------------------------------------------------
# External file loaders
# ---------------------------------------------------------------------------

def load_csv_file(path: Path) -> int:
    """Load tickets from a CSV file (must have headers matching the tickets table)."""
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    logger.info("Loaded %d rows from CSV %s", len(rows), path)
    return load_tickets_to_db(rows)


def load_json_file(path: Path) -> int:
    """Load tickets or docs from a JSON file (list of dicts)."""
    data: list[dict] = json.loads(path.read_text(encoding="utf-8"))
    logger.info("Loaded %d records from JSON %s", len(data), path)
    if data and "ticket_id" in data[0]:
        return load_tickets_to_db(data)
    return load_docs_to_db(data)


def load_markdown_file(path: Path, doc_type: str = "policy") -> int:
    """Load a Markdown file as a raw policy doc."""
    content = path.read_text(encoding="utf-8")
    title_match = re.search(r"^#\s+(.+)", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    return load_docs_to_db([{
        "source":   path.name,
        "doc_type": doc_type,
        "title":    title,
        "content":  content,
    }])


def ingest_all(n_tickets: int = 500, include_docs: bool = True) -> dict[str, int]:
    """Generate synthetic data and load everything into the database."""
    results: dict[str, int] = {}
    tickets = generate_tickets(n_tickets)
    results["tickets"] = load_tickets_to_db(tickets)
    if include_docs:
        results["docs"] = load_docs_to_db(FAQ_DOCS)
    return results
