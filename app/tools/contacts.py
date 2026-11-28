"""`contacts`: look people up, and remember numbers and addresses you tell Jarvis.

"Remember that Chandu's number is 98765 43210" -> saved to the contacts file (data/jarvis_secrets,
which the file and terminal tools can't read). The email and whatsapp tools use the same book,
together with your Google Contacts once Google is connected.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from app.errors import ErrorType
from app.integrations.contacts import ContactBook, looks_like_phone, normalize_phone
from app.security.risk import RiskLevel
from app.tools.base import Tool, ToolArgs, ToolContext, ToolResult

_EMAIL = re.compile(r"^[^@\s,;<>]{1,64}@[^@\s,;<>]{1,255}\.[A-Za-z]{2,}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class ContactsArgs(ToolArgs):
    action: Literal["find", "save"] = Field(..., description="look a person up, or remember details.")
    name: str = Field(..., min_length=1, max_length=60, description="The person's name.")
    phone: str | None = Field(None, max_length=30, description="Phone number to remember (save).")
    email: str | None = Field(None, max_length=120, description="Email address to remember (save).")


class ContactsTool(Tool):
    name = "contacts"
    description = "Find a contact's phone number and email, or remember a number or email for a name."
    risk_level = RiskLevel.READ_ONLY
    Args = ContactsArgs

    def __init__(self, contacts: ContactBook | None = None, default_country_code: str = "91"):
        self._contacts = contacts
        self.country_code = default_country_code

    @property
    def contacts(self) -> ContactBook:
        if self._contacts is None:
            self._contacts = ContactBook()
        return self._contacts

    def assess_risk(self, args: ContactsArgs) -> RiskLevel:
        return RiskLevel.LOW if args.action == "save" else RiskLevel.READ_ONLY

    def describe(self, args: ContactsArgs) -> str:
        return f"remember details for {args.name}" if args.action == "save" else f"look up {args.name}"

    def execute(self, args: ContactsArgs, ctx: ToolContext) -> ToolResult:
        name = " ".join(_CONTROL.sub(" ", args.name).split())
        if args.action == "find":
            found = self.contacts.find(name)
            if not found:
                return ToolResult.failure(f"I don't have anyone called {name[:40]}.", ErrorType.NOT_FOUND)
            people = [{"name": c.name, "phones": [f"+{d}" for p in c.phones if (d := normalize_phone(p, self.country_code))],
                       "emails": c.emails} for c in found[:5]]
            first = people[0]
            parts = []
            if first["phones"]:
                parts.append(f"{len(first['phones'])} number" + ("s" if len(first["phones"]) != 1 else ""))
            if first["emails"]:
                parts.append(f"{len(first['emails'])} email" + ("s" if len(first["emails"]) != 1 else ""))
            summary = f"I found {first['name'][:40]}: " + (" and ".join(parts) if parts else "no number or email") + "."
            if len(people) > 1:
                summary += f" {len(people) - 1} other contact{'s' if len(people) > 2 else ''} matched too."
            result = ToolResult.success(summary, contacts=people)
            result.untrusted = True  # names and numbers may come from Google Contacts
            return result

        phone, email = (args.phone or "").strip(), (args.email or "").strip()
        if not phone and not email:
            return ToolResult.failure("Tell me a phone number or an email address to remember.", ErrorType.INVALID_COMMAND)
        stored_phone = None
        if phone:
            digits = normalize_phone(phone, self.country_code) if looks_like_phone(phone) else None
            if digits is None:
                return ToolResult.failure("That doesn't look like a phone number.", ErrorType.INVALID_COMMAND)
            stored_phone = f"+{digits}"
        if email and not _EMAIL.match(email):
            return ToolResult.failure("That doesn't look like an email address.", ErrorType.INVALID_COMMAND)
        person = self.contacts.add(name, phone=stored_phone, email=email or None)
        saved = " and ".join(x for x in ("number" if stored_phone else "", "email" if email else "") if x)
        return ToolResult.success(f"I'll remember {person.name}'s {saved}.")
