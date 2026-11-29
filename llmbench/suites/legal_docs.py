"""Procedurally generated contracts with planted issues and exact answer keys.

Two document families:
  * Master Subscription Agreement (SaaS) - commercial terms, risk allocation, amendments
  * Employment Agreement - compensation, restrictive covenants, IP, dispute resolution

Every document is fully determined by its seed. Planted features:
  * clause variants that change risk flags (assignment, data use, indemnity carve-outs, ...)
  * clauses that are omitted entirely (answer must be NOT_STATED)
  * an executed amendment that overrides earlier terms, or a DRAFT amendment that must be ignored
  * an order-of-precedence conflict between the body and an exhibit (employment)
  * drafting errors: word/numeral mismatch, a cross-reference to a non-existent section, and the
    name of a company that is not a party (copy-paste from another deal)
"""
from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field
from typing import Callable

# ----------------------------------------------------------------- helpers
_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("-" + _ONES[o] if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + (" " + words(r) if r else "")
    for div, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= div:
            q, r = divmod(n, div)
            return words(q) + " " + name + (" " + words(r) if r else "")
    raise ValueError(n)


def title_words(n: int) -> str:
    return " ".join("-".join(p.capitalize() for p in w.split("-")) for w in words(n).split(" "))


def money(n: int) -> str:
    return f"{title_words(n)} Dollars (US${n:,})"


def add_years(d: dt.date, years: int) -> dt.date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # Feb 29 -> Feb 28
        return d.replace(year=d.year + years, day=28)


def long_date(d: dt.date) -> str:
    return f"{d:%B} {d.day}, {d.year}"


_PCT_WORDS = {1.0: "one percent", 1.25: "one and one-quarter percent", 1.5: "one and one-half percent",
              3: "three percent", 5: "five percent", 7: "seven percent", 10: "ten percent",
              15: "fifteen percent", 20: "twenty percent", 25: "twenty-five percent"}


def pct_text(p) -> str:
    num = f"{p:g}%"
    return f"{_PCT_WORDS[p]} ({num})"


COMPANIES = [
    "Halvorsen Data Systems, Inc.", "Brightmoor Analytics LLC", "Quillstone Software Corp.",
    "Ardent Ridge Logistics, Inc.", "Tamsin & Vale Health Partners LLC", "Corvane Industries, Inc.",
    "Pellucid Cloud Services, Inc.", "Marrowfield Retail Group, LLC", "Kestrel Bay Medical Group, P.C.",
    "Silverline Freight Co.", "Northgate Biologics, Inc.", "Larkspur Insurance Holdings, Inc.",
    "Emberwood Capital Advisors LLC", "Ostrava Manufacturing Corp.", "Bluefen Energy Partners, LLC",
    "Calloway & Trent Architects, LLP", "Ridgecrest Pharmacy Services, Inc.", "Wexmoor Education Group, Inc.",
]
FOREIGN = ["Westbrook Holdings LLC", "Northwind Analytics, Inc.", "Granite Peak Solutions Corp.",
           "Saltmarsh Digital, Inc.", "Copperline Ventures LLC"]
PEOPLE = ["Dana Whitfield", "Marcus Oyelaran", "Priya Ramaswamy", "Tomasz Kowalczyk", "Elena Marchetti",
          "Jordan Abernathy", "Keiko Tanabe", "Samuel Okafor", "Rhea Castellanos", "Owen Lindqvist",
          "Fatima Al-Rashid", "Graham Pennington"]
STATES = {
    "Delaware": "New Castle County", "New York": "New York County", "Texas": "Travis County",
    "Illinois": "Cook County", "Massachusetts": "Suffolk County", "Washington": "King County",
    "Colorado": "Denver County", "Georgia": "Fulton County", "North Carolina": "Mecklenburg County",
    "Pennsylvania": "Philadelphia County", "Ohio": "Franklin County", "Minnesota": "Hennepin County",
}
CITIES = ["Boston", "Chicago", "Denver", "Austin", "Seattle", "Atlanta", "Charlotte", "Minneapolis", "Columbus"]
STREETS = ["Harbor Point Drive", "Linden Avenue", "Commerce Parkway", "Old Mill Road", "Riverside Plaza",
           "Market Street", "Wexford Lane", "Summit Boulevard"]


# ----------------------------------------------------------------- doc model
@dataclass
class Sec:
    key: str
    heading: str
    render: Callable


@dataclass
class Art:
    key: str
    title: str
    secs: list


class Ctx:
    """Tracks section numbers and records exactly where planted drafting errors land."""

    def __init__(self, plan: dict, party_word: str):
        self.num: dict[str, str] = {}
        self.art: dict[str, str] = {}
        self.current: str | None = None
        self.plan = plan
        self.party_word = party_word
        self.errors: set[str] = set()
        self.used: set[str] = set()

    def ref(self, key: str, site: str | None = None) -> str:
        if site and self.plan.get("xref") == site:
            self._hit(site)
            return self.plan["fake_ref"]
        return self.num[key]

    def n(self, value: int, unit: str = "days", site: str | None = None) -> str:
        if site and self.plan.get("numeral") == site:
            self._hit(site)
            return f"{words(value)} ({self.plan['numeral_wrong'](value)}) {unit}"
        return f"{words(value)} ({value}) {unit}"

    def party(self, site: str | None = None, word: str | None = None) -> str:
        if site and self.plan.get("party") == site:
            self._hit(site)
            return self.plan["foreign"]
        return word or self.party_word

    def _hit(self, site):
        self.errors.add(self.current)
        self.used.add(site)


def assemble(arts: list[Art], ctx: Ctx) -> str:
    for i, a in enumerate(arts, 1):
        ctx.art[a.key] = str(i)
        for j, s in enumerate(a.secs, 1):
            ctx.num[s.key] = f"{i}.{j}"
    out = []
    for i, a in enumerate(arts, 1):
        out.append(f"ARTICLE {i}. {a.title.upper()}")
        for s in a.secs:
            ctx.current = ctx.num[s.key]
            body = s.render(ctx)
            head = f"{ctx.num[s.key]} {s.heading}. " if s.heading else f"{ctx.num[s.key]} "
            out.append(head + body)
    ctx.current = None
    return "\n\n".join(out).strip()


def pick_errors(rng: random.Random, numeral_sites, xref_sites, party_sites, n_articles: int) -> dict:
    k = rng.choices([0, 1, 2, 3], weights=[2, 3.5, 3, 1.5])[0]
    kinds = rng.sample(["numeral", "xref", "party"], k)
    plan: dict = {}
    if "numeral" in kinds:
        plan["numeral"] = rng.choice(numeral_sites)
        bump = rng.choice([5, 10, 15, 30])
        plan["numeral_wrong"] = lambda v, b=bump: v + b
    if "xref" in kinds:
        plan["xref"] = rng.choice(xref_sites)
        plan["fake_ref"] = f"{n_articles + rng.randint(2, 4)}.{rng.randint(1, 5)}"
    if "party" in kinds:
        plan["party"] = rng.choice(party_sites)
        plan["foreign"] = rng.choice(FOREIGN)
    return plan


def _amend_dates(rng, start: dt.date) -> dt.date:
    return start + dt.timedelta(days=rng.randint(60, 200))


def _signature_block(left_label, left_name, left_signer, right_label, right_name, right_signer, executed=True,
                     date: dt.date | None = None) -> str:
    def blk(label, name, signer):
        if not executed:
            return f"{label}: {name}\n\nBy: ______________________\nName: ____________________\nTitle: ___________________\nDate: ____________________"
        nm, title = signer
        return (f"{label}: {name}\n\nBy: /s/ {nm}\nName: {nm}\nTitle: {title}"
                + (f"\nDate: {long_date(date)}" if date else ""))
    return blk(left_label, left_name, left_signer) + "\n\n" + blk(right_label, right_name, right_signer)


# ======================================================================
#  Master Subscription Agreement
# ======================================================================
MSA_QUESTIONS = [
    ("provider_name", "string", "Full legal name of the party providing the Services."),
    ("customer_name", "string", "Full legal name of the customer party."),
    ("effective_date", "date", "Effective Date of the Agreement."),
    ("initial_term_end_date", "date", "Last day of the Initial Term."),
    ("auto_renews", "boolean", "Does the Agreement renew automatically at the end of the Initial Term?"),
    ("nonrenewal_notice_days", "integer|NOT_STATED", "Minimum days of prior written notice required to prevent automatic renewal."),
    ("payment_terms_days", "integer", "Number of days after the invoice date within which undisputed invoices must be paid."),
    ("late_fee_monthly_pct", "number", "Monthly interest rate on late payments, as a percentage (e.g. 1.5 for 1.5%)."),
    ("max_annual_fee_increase_pct", "number|UNCAPPED", "Maximum percentage by which Provider may increase fees for a renewal or 12-month period, or \"UNCAPPED\" if Provider may change fees without a stated percentage limit."),
    ("liability_cap_usd", "number", "General cap on each party's aggregate liability, in US dollars."),
    ("customer_indemnity_excluded_from_cap", "boolean", "Are Customer's indemnification obligations excluded from (i.e. not subject to) the liability cap?"),
    ("termination_for_convenience", "enum:BOTH|PROVIDER_ONLY|CUSTOMER_ONLY|NEITHER", "Which party or parties may terminate the Agreement for convenience (without cause)?"),
    ("assignment", "enum:CONSENT_REQUIRED_BOTH|MERGER_EXCEPTION_BOTH|PROVIDER_UNRESTRICTED", "CONSENT_REQUIRED_BOTH = neither party may assign without the other's consent, with no exception; MERGER_EXCEPTION_BOTH = consent required except that either party may assign in a merger/acquisition/sale of substantially all assets; PROVIDER_UNRESTRICTED = Provider may assign without consent while Customer needs consent."),
    ("provider_may_use_data_for_training", "boolean", "Does the Agreement permit Provider to use Customer Data (including in de-identified or aggregated form) to train or improve machine-learning models or Provider's products?"),
    ("breach_notification_hours", "integer|NOT_STATED", "Maximum hours within which Provider must notify Customer of a Security Incident."),
    ("governing_law_state", "string|NOT_STATED", "US state whose law governs the Agreement (state name only)."),
    ("confidentiality_survival_years", "integer", "Number of years after the Term that the general confidentiality obligations continue."),
    ("uptime_commitment_pct", "number", "Monthly availability commitment, as a percentage."),
    ("sla_credits_sole_remedy", "boolean", "Are service credits Customer's sole and exclusive remedy for failing to meet the availability commitment?"),
]


def generate_msa(seed: int, size: str = "standard") -> dict:
    rng = random.Random(f"msa-{seed}")
    prov, cust = rng.sample(COMPANIES, 2)
    prov_state, cust_state = rng.choice(list(STATES)), rng.choice(list(STATES))
    eff = dt.date(2023, 1, 1) + dt.timedelta(days=rng.randint(0, 1000))
    years = rng.choice([1, 2, 3])
    end = add_years(eff, years) - dt.timedelta(days=1)
    P = {
        "auto_renew": rng.random() < 0.7,
        "nonrenew_days": rng.choice([30, 45, 60, 90]),
        "pay_days": rng.choice([15, 30, 45, 60]),
        "late": rng.choice([1.0, 1.25, 1.5]),
        "fee_cap": rng.choice([3, 5, 7, None]),
        "annual_fee": rng.choice([48_000, 96_000, 150_000, 240_000, 420_000]),
        "cap": rng.choice([250_000, 500_000, 1_000_000, 2_000_000, 5_000_000]),
        "cust_indem_uncapped": rng.random() < 0.5,
        "tfc": rng.choice(["BOTH", "PROVIDER_ONLY", "CUSTOMER_ONLY", "NEITHER"]),
        "tfc_days": rng.choice([30, 60, 90]),
        "assign": rng.choice(["CONSENT_REQUIRED_BOTH", "MERGER_EXCEPTION_BOTH", "PROVIDER_UNRESTRICTED"]),
        "training": rng.random() < 0.5,
        "breach_hours": rng.choice([24, 48, 72, None, None]),
        "law": rng.choice(list(STATES) + [None, None]),
        "conf_years": rng.choice([2, 3, 5]),
        "uptime": rng.choice([99.5, 99.9, 99.95]),
        "sla_sole": rng.random() < 0.5,
    }
    # ---- amendment plan
    amend = None
    if rng.random() < 0.7:
        status = "draft" if rng.random() < 0.3 else "executed"
        candidates = ["pay_days", "cap"] + (["nonrenew_days"] if P["auto_renew"] else []) + \
                     (["breach_hours"] if P["breach_hours"] else [])
        changes = {}
        for f in rng.sample(candidates, rng.randint(1, min(3, len(candidates)))):
            if f == "pay_days":
                changes[f] = rng.choice([d for d in (15, 30, 45, 60) if d != P[f]])
            elif f == "cap":
                changes[f] = rng.choice([c for c in (250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000) if c != P[f]])
            elif f == "nonrenew_days":
                changes[f] = rng.choice([d for d in (30, 45, 60, 90, 120) if abs(d - P[f]) >= 15])
            elif f == "breach_hours":
                changes[f] = rng.choice([h for h in (24, 48, 72) if h != P[f]])
        amend = {"status": status, "changes": changes, "date": _amend_dates(rng, eff),
                 "notice_contact": rng.random() < 0.6}

    numeral_sites = ["disputes", "cure", "export", "warranty_cure", "insurance_cert", "force_majeure", "deletion"]
    xref_sites = ["survival", "indem_ref", "effect_ref", "conf_def_ref"]
    party_sites = ["subcontractors", "warranty", "insurance"]
    plan = pick_errors(rng, numeral_sites, xref_sites, party_sites, n_articles=11)
    ctx = Ctx(plan, "Provider")

    def renewal(c):
        if P["auto_renew"]:
            return ("Upon expiration of the Initial Term, this Agreement shall automatically renew for successive renewal "
                    "terms of twelve (12) months each (each, a \"Renewal Term\" and, together with the Initial Term, the "
                    "\"Term\"), unless either Party gives the other written notice of non-renewal at least "
                    f"{c.n(P['nonrenew_days'])} prior to the expiration of the then-current term.")
        return ("This Agreement shall expire at the end of the Initial Term unless the Parties agree in a signed writing "
                "to renew it, on terms mutually agreed by the Parties (the Initial Term together with any such renewal, "
                "the \"Term\"). Nothing in this Agreement obligates either Party to agree to any renewal.")

    def fee_increase(c):
        if P["fee_cap"]:
            return ("Provider may increase the Subscription Fees effective as of the start of any Renewal Term or any "
                    f"subsequent anniversary of the Effective Date by no more than {pct_text(P['fee_cap'])} over the fees in "
                    f"effect for the immediately preceding twelve (12) month period, upon at least {c.n(60)} prior "
                    "written notice to Customer.")
        return ("Provider may modify the Subscription Fees or introduce new fees at any time upon "
                f"{c.n(30)} prior written notice to Customer, and such modified fees shall apply from the "
                "date stated in Provider's notice.")

    def tfc(c):
        d = c.n(P["tfc_days"])
        return {
            "BOTH": f"Either Party may terminate this Agreement for convenience upon {d} prior written notice to the other Party.",
            "CUSTOMER_ONLY": (f"Customer may terminate this Agreement for convenience upon {d} prior written notice to "
                              "Provider. Provider may not terminate this Agreement for convenience."),
            "PROVIDER_ONLY": (f"Provider may terminate this Agreement for convenience upon {d} prior written notice to "
                              "Customer. Customer acknowledges that the Subscription Fees reflect a committed term and "
                              "that Customer may not terminate this Agreement for convenience."),
            "NEITHER": "Neither Party may terminate this Agreement for convenience. This Agreement may be terminated only as expressly provided in this Article.",
        }[P["tfc"]]

    def data_use(c):
        if P["training"]:
            return ("Customer grants Provider a non-exclusive, worldwide, royalty-free license to host, copy, process and "
                    "display Customer Data as necessary to provide the Services. In addition, Provider may use Customer "
                    "Data in de-identified or aggregated form to develop, train and improve Provider's products, services "
                    "and machine-learning models, provided that such use does not identify Customer or any individual.")
        return ("Customer grants Provider a non-exclusive, worldwide, royalty-free license to host, copy, process and "
                "display Customer Data solely as necessary to provide the Services to Customer. Provider shall not use "
                "Customer Data for any other purpose and shall not use Customer Data, in any form, to train or improve "
                "any machine-learning model. Provider may collect aggregate statistics about the operation of the "
                "Services that do not contain Customer Data.")

    def assignment(c):
        return {
            "CONSENT_REQUIRED_BOTH": ("Neither Party may assign or transfer this Agreement, in whole or in part, whether by "
                                      "operation of law, merger or otherwise, without the prior written consent of the other "
                                      "Party. Any attempted assignment in violation of this Section is void."),
            "MERGER_EXCEPTION_BOTH": ("Neither Party may assign this Agreement without the prior written consent of the other "
                                      "Party, except that either Party may assign this Agreement in its entirety, without "
                                      "consent, to a successor in connection with a merger, acquisition, corporate "
                                      "reorganization or sale of all or substantially all of its assets. Any attempted "
                                      "assignment in violation of this Section is void."),
            "PROVIDER_UNRESTRICTED": ("Customer may not assign this Agreement without Provider's prior written consent. "
                                      "Provider may assign this Agreement, in whole or in part, to any Affiliate or to any "
                                      "third party without Customer's consent upon written notice to Customer. Any attempted "
                                      "assignment in violation of this Section is void."),
        }[P["assign"]]

    def exclusions(c):
        items = [f"a Party's breach of Article {c.art['conf']}",
                 f"Provider's obligations under Section {c.ref('ind_provider')}"]
        if P["cust_indem_uncapped"]:
            items.append(f"Customer's obligations under Section {c.ref('ind_customer')}")
        items += ["a Party's gross negligence, fraud or willful misconduct",
                  "Customer's obligation to pay Subscription Fees and other amounts due"]
        listed = "; ".join(f"({chr(97 + i)}) {t}" for i, t in enumerate(items))
        listed = listed.rsplit("; ", 1)
        listed = "; or ".join(listed)
        return (f"The limitations in Sections {c.ref('liab_exclusion')} and {c.ref('liab_cap')} shall not apply to "
                f"{listed}.")

    def sla(c):
        s = (f"Provider shall make the Services available at least {P['uptime']}% of the time in each calendar month, "
             f"excluding scheduled maintenance announced at least {c.n(48, 'hours')} in advance (the \"Uptime "
             "Commitment\"). If Provider fails to meet the Uptime Commitment in any month, Customer will be entitled to "
             "the service credits described in the Documentation (\"Service Credits\") upon written request made within "
             f"{c.n(30)} after the end of that month. ")
        if P["sla_sole"]:
            s += ("Service Credits are Customer's sole and exclusive remedy, and Provider's sole liability, for any "
                  "failure to meet the Uptime Commitment.")
        else:
            s += ("Service Credits are in addition to, and not in lieu of, any other rights or remedies available to "
                  "Customer under this Agreement or at law, including Customer's right to terminate this Agreement under "
                  f"Section {c.ref('term_cause')}.")
        return s

    arts = [
        Art("defs", "Definitions", [
            Sec("d_aff", "", lambda c: "\"Affiliate\" means any entity that directly or indirectly controls, is controlled by, or is under common control with a Party, where \"control\" means ownership of more than fifty percent (50%) of the voting interests of the entity."),
            Sec("d_data", "", lambda c: "\"Customer Data\" means all data, information and materials submitted to the Services by or on behalf of Customer or its Users, including any personal information contained therein."),
            Sec("d_doc", "", lambda c: "\"Documentation\" means Provider's then-current user guides and technical specifications for the Services that Provider makes available to Customer."),
            Sec("d_svc", "", lambda c: "\"Services\" means the hosted software-as-a-service offerings identified in an Order Form, together with related support and the Documentation."),
            Sec("d_of", "", lambda c: "\"Order Form\" means an ordering document executed by both Parties that references this Agreement and specifies the Services, quantities and Subscription Fees. The initial Order Form is attached as Exhibit A."),
            Sec("d_users", "", lambda c: "\"Users\" means individuals authorized by Customer to use the Services under Customer's account, who may include employees and contractors of Customer and its Affiliates."),
            Sec("d_si", "", lambda c: "\"Security Incident\" means any unauthorized access to, or acquisition, disclosure or loss of, Customer Data in Provider's possession or control."),
            Sec("d_ci", "", lambda c: f"\"Confidential Information\" has the meaning given in Section {c.ref('conf_obl', site='conf_def_ref')}."),
        ]),
        Art("svc", "Services", [
            Sec("svc_prov", "Provision of Services", lambda c: "Subject to the terms of this Agreement and payment of all applicable fees, Provider grants Customer a non-exclusive, non-transferable right during the Term to access and use the Services for Customer's internal business purposes, in accordance with the Documentation and the usage limits stated in the applicable Order Form."),
            Sec("svc_restr", "Restrictions", lambda c: "Customer shall not (a) sublicense, resell or make the Services available to any third party other than its Users; (b) reverse engineer, decompile or attempt to derive the source code of the Services; (c) use the Services to store or transmit malicious code or infringing material; or (d) access the Services in order to build a competing product or service."),
            Sec("svc_sub", "Subcontractors", lambda c: f"Provider may engage subcontractors to perform portions of the Services, provided that {c.party('subcontractors')} remains responsible for the acts and omissions of its subcontractors as if they were its own and that each subcontractor is bound by written obligations at least as protective of Customer Data as those in this Agreement."),
            Sec("svc_sla", "Service Levels", sla),
        ]),
        Art("fees", "Fees and Payment", [
            Sec("fees_fees", "Fees", lambda c: f"Customer shall pay the subscription fees set forth in each Order Form (the \"Subscription Fees\"). Except as expressly provided in this Agreement, Subscription Fees are non-cancellable and non-refundable."),
            Sec("fees_pay", "Payment Terms", lambda c: f"Provider shall invoice Customer annually in advance. Customer shall pay all undisputed amounts within {c.n(P['pay_days'])} after the date of the applicable invoice, by wire transfer or ACH to the account designated by Provider."),
            Sec("fees_late", "Late Payments", lambda c: f"Undisputed amounts not paid when due shall accrue interest at the rate of {pct_text(P['late'])} per month, or the maximum rate permitted by applicable law, whichever is less, from the due date until paid."),
            Sec("fees_inc", "Fee Changes", fee_increase),
            Sec("fees_tax", "Taxes", lambda c: "Fees are exclusive of all sales, use, value-added, withholding and similar taxes. Customer shall pay all such taxes, other than taxes based on Provider's net income, property or employees."),
            Sec("fees_disp", "Disputed Invoices", lambda c: f"Customer may dispute any invoiced amount in good faith by notifying Provider in writing within {c.n(15, site='disputes')} after receipt of the invoice, describing the disputed amount in reasonable detail. The Parties shall work together in good faith to resolve any such dispute promptly."),
        ]),
        Art("term", "Term and Termination", [
            Sec("term_init", "Initial Term", lambda c: f"This Agreement commences on the Effective Date and continues until {long_date(end)} (the \"Initial Term\"), unless earlier terminated in accordance with this Article {c.art['term']}."),
            Sec("term_renew", "Renewal" if P["auto_renew"] else "Expiration", renewal),
            Sec("term_cause", "Termination for Cause", lambda c: f"Either Party may terminate this Agreement upon written notice if the other Party materially breaches this Agreement and fails to cure such breach within {c.n(30, site='cure')} after receiving written notice describing the breach in reasonable detail. Either Party may also terminate this Agreement immediately upon written notice if the other Party becomes the subject of a petition in bankruptcy or any proceeding relating to insolvency, receivership, liquidation or assignment for the benefit of creditors."),
            Sec("term_conv", "Termination for Convenience", tfc),
            Sec("term_effect", "Effect of Termination", lambda c: f"Upon any termination or expiration of this Agreement, (a) all rights granted to Customer under this Agreement shall terminate; (b) Customer shall pay all fees accrued through the effective date of termination; and (c) for {c.n(30, site='export')} following termination, Provider shall make Customer Data available to Customer for export, after which Provider shall delete Customer Data in accordance with Section {c.ref('data_sec', site='effect_ref')}."),
            Sec("term_surv", "Survival", lambda c: f"Sections {c.ref('fees_fees', site='survival')}, {c.ref('fees_late')}, {c.ref('fees_tax')}, {c.ref('term_effect')} and this Section {c.ref('term_surv')}, and Articles {c.art['conf']}, {c.art['indem']}, {c.art['liab']} and {c.art['gen']}, shall survive any termination or expiration of this Agreement."),
        ]),
        Art("conf", "Confidentiality", [
            Sec("conf_obl", "Confidential Information", lambda c: "\"Confidential Information\" means any non-public information disclosed by or on behalf of one Party (\"Discloser\") to the other Party (\"Recipient\") that is marked as confidential or that a reasonable person would understand to be confidential given the nature of the information and the circumstances of disclosure. Customer Data is Customer's Confidential Information. Recipient shall (a) use Discloser's Confidential Information only to perform its obligations or exercise its rights under this Agreement; (b) not disclose it to any third party except to its and its Affiliates' employees, contractors and professional advisors who need to know it and are bound by confidentiality obligations at least as protective as those in this Article; and (c) protect it using at least the degree of care it uses for its own similar information, and no less than reasonable care."),
            Sec("conf_excl", "Exclusions", lambda c: "Confidential Information does not include information that (a) is or becomes generally available to the public without breach of this Agreement; (b) was known to Recipient before receipt from Discloser without restriction; (c) is received from a third party without restriction and without breach of any obligation owed to Discloser; or (d) is independently developed by Recipient without use of Discloser's Confidential Information."),
            Sec("conf_comp", "Compelled Disclosure", lambda c: "Recipient may disclose Confidential Information to the extent required by law, regulation or court order, provided that Recipient gives Discloser prompt prior written notice (where legally permitted) and reasonable assistance, at Discloser's expense, in seeking a protective order or other confidential treatment."),
            Sec("conf_dur", "Duration", lambda c: f"The obligations in this Article {c.art['conf']} shall continue during the Term and for {c.n(P['conf_years'], 'years')} thereafter, except that obligations with respect to trade secrets shall continue for as long as the information remains a trade secret under applicable law."),
        ]),
        Art("data", "Data Protection and Security", [
            Sec("data_own", "Ownership of Customer Data", lambda c: "As between the Parties, Customer owns all right, title and interest in and to Customer Data. Nothing in this Agreement transfers ownership of Customer Data to Provider."),
            Sec("data_use", "Use of Customer Data", data_use),
            Sec("data_sec", "Security Measures", lambda c: f"Provider shall maintain administrative, physical and technical safeguards designed to protect the security, confidentiality and integrity of Customer Data, including encryption of Customer Data in transit and at rest, role-based access controls and annual third-party penetration testing. Provider shall securely delete Customer Data within {c.n(90, site='deletion')} after the end of the export period described in Section {c.ref('term_effect')}."),
        ] + ([Sec("data_si", "Security Incidents", lambda c: f"Provider shall notify Customer in writing without undue delay, and in any event within {c.n(P['breach_hours'], 'hours')}, after becoming aware of a Security Incident, and shall provide information reasonably requested by Customer regarding the nature and scope of the Security Incident and the remediation steps taken.")] if P["breach_hours"] else [])),
        Art("war", "Warranties", [
            Sec("war_mut", "Mutual Warranties", lambda c: "Each Party represents and warrants that it is duly organized, validly existing and in good standing under the laws of its jurisdiction of organization; that it has full power and authority to enter into and perform this Agreement; and that its performance of this Agreement will not violate any other agreement to which it is a party."),
            Sec("war_prov", "Service Warranty", lambda c: f"{c.party('warranty')} warrants that the Services will perform materially in accordance with the Documentation during the Term. Customer's exclusive remedy for breach of this warranty shall be for Provider to use commercially reasonable efforts to correct the non-conformity and, if Provider is unable to do so within {c.n(30, site='warranty_cure')} after receiving Customer's written notice, for either Party to terminate the affected Order Form, in which case Provider shall refund any prepaid fees for the remainder of the subscription term."),
            Sec("war_disc", "Disclaimer", lambda c: f"EXCEPT AS EXPRESSLY PROVIDED IN THIS ARTICLE {c.art['war']}, THE SERVICES ARE PROVIDED \"AS IS\" AND EACH PARTY DISCLAIMS ALL OTHER WARRANTIES, EXPRESS OR IMPLIED, INCLUDING ANY IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT."),
        ]),
        Art("indem", "Indemnification", [
            Sec("ind_provider", "Indemnification by Provider", lambda c: "Provider shall defend Customer and its Affiliates against any claim, demand, suit or proceeding brought by a third party alleging that the Services infringe or misappropriate such third party's patent, copyright, trademark or trade secret, and shall pay any damages, costs and reasonable attorneys' fees finally awarded against Customer or agreed in a settlement approved by Provider."),
            Sec("ind_customer", "Indemnification by Customer", lambda c: f"Customer shall defend Provider against any claim, demand, suit or proceeding brought by a third party arising from Customer Data or from Customer's use of the Services in breach of Section {c.ref('svc_restr')}, and shall pay any damages, costs and reasonable attorneys' fees finally awarded against Provider or agreed in a settlement approved by Customer."),
            Sec("ind_proc", "Procedure", lambda c: f"The indemnified Party shall (a) promptly notify the indemnifying Party in writing of the claim; (b) give the indemnifying Party sole control of the defense and settlement of the claim, provided that no settlement may impose any admission of fault or unreimbursed obligation on the indemnified Party without its prior written consent; and (c) provide reasonable cooperation at the indemnifying Party's expense. The obligations in this Article {c.art['indem']} are subject to Section {c.ref('liab_excl', site='indem_ref')}."),
        ]),
        Art("liab", "Limitation of Liability", [
            Sec("liab_exclusion", "Exclusion of Indirect Damages", lambda c: f"EXCEPT FOR THE MATTERS DESCRIBED IN SECTION {c.ref('liab_excl')}, IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, OR FOR ANY LOSS OF PROFITS, REVENUE OR GOODWILL, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES."),
            Sec("liab_cap", "Liability Cap", lambda c: f"EXCEPT FOR THE MATTERS DESCRIBED IN SECTION {c.ref('liab_excl')}, EACH PARTY'S TOTAL AGGREGATE LIABILITY ARISING OUT OF OR RELATING TO THIS AGREEMENT, WHETHER IN CONTRACT, TORT OR OTHERWISE, SHALL NOT EXCEED {money(P['cap']).upper()}."),
            Sec("liab_excl", "Exclusions", exclusions),
        ]),
        Art("ins", "Insurance", [
            Sec("ins_cov", "Coverage", lambda c: f"During the Term, {c.party('insurance')} shall maintain, at its own expense, commercial general liability insurance with limits of not less than US$2,000,000 per occurrence, and technology errors and omissions insurance (including network security and privacy liability coverage) with limits of not less than US$5,000,000 per claim, in each case with insurers rated A- or better."),
            Sec("ins_cert", "Certificates", lambda c: f"Upon Customer's written request, Provider shall furnish certificates of insurance evidencing the coverage required by this Article within {c.n(10, site='insurance_cert')} after the request."),
        ]),
        Art("gen", "General Provisions", [
            Sec("gen_assign", "Assignment", assignment),
        ] + ([Sec("gen_law", "Governing Law and Venue", lambda c: f"This Agreement shall be governed by and construed in accordance with the laws of the State of {P['law']}, without regard to its conflict of laws principles. Each Party irrevocably submits to the exclusive jurisdiction of the state and federal courts located in {STATES[P['law']]}, {P['law']}, for any action arising out of or relating to this Agreement.")] if P["law"] else []) + [
            Sec("gen_notice", "Notices", lambda c: "All notices under this Agreement shall be in writing and delivered by hand, by nationally recognized overnight courier, or by email with confirmation of receipt, to the addresses set forth in the preamble to this Agreement (or such other address as a Party designates by notice). Notices are effective upon receipt."),
            Sec("gen_fm", "Force Majeure", lambda c: f"Neither Party shall be liable for any delay or failure to perform its obligations (other than payment obligations) caused by events beyond its reasonable control, including natural disasters, war, terrorism, labor disputes, government action and widespread internet or utility failures. If such an event continues for more than {c.n(60, site='force_majeure')}, either Party may terminate the affected Order Form upon written notice."),
            Sec("gen_rel", "Relationship of the Parties", lambda c: "The Parties are independent contractors. Nothing in this Agreement creates a partnership, franchise, joint venture, agency or employment relationship between the Parties."),
            Sec("gen_sev", "Severability and Waiver", lambda c: "If any provision of this Agreement is held unenforceable, it shall be modified to the minimum extent necessary to make it enforceable, and the remaining provisions shall remain in full force and effect. No failure or delay in exercising any right shall operate as a waiver of that right."),
            Sec("gen_entire", "Entire Agreement; Amendment", lambda c: "This Agreement, together with all Order Forms, constitutes the entire agreement between the Parties regarding its subject matter and supersedes all prior and contemporaneous agreements, proposals and representations. This Agreement may be amended only by a written instrument signed by authorized representatives of both Parties."),
            Sec("gen_cp", "Counterparts", lambda c: "This Agreement may be executed in counterparts, including by electronic signature, each of which is deemed an original and all of which together constitute one instrument."),
        ]),
    ]
    body = assemble(arts, ctx)
    signers = rng.sample(PEOPLE, 4)
    preamble = (
        "MASTER SUBSCRIPTION AGREEMENT\n\n"
        f"This Master Subscription Agreement (this \"Agreement\") is entered into as of {long_date(eff)} (the \"Effective Date\") "
        f"by and between {prov}, a {prov_state} entity with its principal place of business at {rng.randint(100, 9900)} "
        f"{rng.choice(STREETS)}, {rng.choice(CITIES)} (\"Provider\"), and {cust}, a {cust_state} entity with its principal "
        f"place of business at {rng.randint(100, 9900)} {rng.choice(STREETS)}, {rng.choice(CITIES)} (\"Customer\"). Provider "
        "and Customer are each a \"Party\" and together the \"Parties\".\n\n"
        "WHEREAS, Provider offers hosted software services, and Customer wishes to subscribe to those services on the terms "
        "of this Agreement;\n\nNOW, THEREFORE, in consideration of the mutual covenants below, the Parties agree as follows:"
    )
    sig = ("IN WITNESS WHEREOF, the Parties have executed this Agreement as of the Effective Date.\n\n"
           + _signature_block("PROVIDER", prov, (signers[0], "Chief Executive Officer"), "CUSTOMER", cust,
                              (signers[1], "Chief Operating Officer")))
    exhibit_a = (
        "EXHIBIT A\nORDER FORM NO. 1\n\n"
        f"This Order Form is entered into under, and is governed by, the Master Subscription Agreement between {prov} and "
        f"{cust} dated as of {long_date(eff)}.\n\n"
        f"Services: Enterprise Analytics Platform (Production and one Sandbox environment)\n"
        f"Authorized Users: {rng.choice([100, 250, 500, 1000])}\n"
        f"Subscription Fees: US${P['annual_fee']:,} per year, invoiced annually in advance\n"
        f"Support: Premium Support (24x7 for Severity 1 issues)\n"
        f"Subscription Start Date: the Effective Date"
    )
    parts = [preamble, body, sig, exhibit_a]
    if size == "long":
        parts.append(_msa_long_exhibits())

    # ---- amendment text
    eff_vals = {k: P[k] for k in ("pay_days", "cap", "nonrenew_days", "breach_hours")}
    if amend:
        lines = []
        idx = 1
        for f, new in amend["changes"].items():
            if f == "pay_days":
                lines.append(f"{idx}. Section {ctx.num['fees_pay']} of the Agreement is hereby amended by deleting the words "
                             f"\"{words(P['pay_days'])} ({P['pay_days']}) days\" and replacing them with \"{words(new)} ({new}) days\".")
            elif f == "cap":
                lines.append(f"{idx}. Section {ctx.num['liab_cap']} of the Agreement is hereby deleted in its entirety and replaced "
                             f"with the following: \"{ctx.num['liab_cap']} Liability Cap. EXCEPT FOR THE MATTERS DESCRIBED IN SECTION "
                             f"{ctx.num['liab_excl']}, EACH PARTY'S TOTAL AGGREGATE LIABILITY ARISING OUT OF OR RELATING TO THIS "
                             f"AGREEMENT SHALL NOT EXCEED {money(new).upper()}.\"")
            elif f == "nonrenew_days":
                lines.append(f"{idx}. Section {ctx.num['term_renew']} of the Agreement is hereby amended by deleting the words "
                             f"\"{words(P['nonrenew_days'])} ({P['nonrenew_days']}) days\" and replacing them with "
                             f"\"{words(new)} ({new}) days\".")
            elif f == "breach_hours":
                lines.append(f"{idx}. In Section {ctx.num['data_si']} of the Agreement, the words \"{words(P['breach_hours'])} "
                             f"({P['breach_hours']}) hours\" are replaced with \"{words(new)} ({new}) hours\".")
            idx += 1
        if amend["notice_contact"]:
            lines.append(f"{idx}. Section {ctx.num['gen_notice']} of the Agreement is amended by adding the following sentence "
                         "at the end: \"Copies of all notices to Customer shall also be sent to the attention of Customer's "
                         "General Counsel.\"")
            idx += 1
        lines.append(f"{idx}. Except as expressly modified by this Amendment, the Agreement remains unchanged and in full force "
                     "and effect. In the event of any conflict between this Amendment and the Agreement, this Amendment controls.")
        executed = amend["status"] == "executed"
        head = "AMENDMENT NO. 1 TO MASTER SUBSCRIPTION AGREEMENT"
        if not executed:
            head = "DRAFT - FOR DISCUSSION PURPOSES ONLY - NOT EXECUTED\n\n" + head + " (PROPOSED)"
        amend_txt = (
            f"{head}\n\nThis Amendment No. 1 (this \"Amendment\") is "
            + ("entered into" if executed else "proposed to be entered into")
            + f" as of {long_date(amend['date'])} by and between {prov} (\"Provider\") and {cust} (\"Customer\"), and amends "
            f"the Master Subscription Agreement between the Parties dated as of {long_date(eff)} (the \"Agreement\"). "
            "Capitalized terms used but not defined in this Amendment have the meanings given in the Agreement.\n\n"
            + "\n\n".join(lines) + "\n\n"
            + _signature_block("PROVIDER", prov, (signers[2], "General Counsel"), "CUSTOMER", cust,
                               (signers[3], "Vice President, Procurement"), executed=executed, date=amend["date"])
        )
        parts.append(amend_txt)
        if executed:
            eff_vals.update(amend["changes"])

    # ---- non-renewal timeliness scenario
    extra_q = []
    answers = {
        "provider_name": prov,
        "customer_name": cust,
        "effective_date": eff.isoformat(),
        "initial_term_end_date": end.isoformat(),
        "auto_renews": P["auto_renew"],
        "nonrenewal_notice_days": eff_vals["nonrenew_days"] if P["auto_renew"] else "NOT_STATED",
        "payment_terms_days": eff_vals["pay_days"],
        "late_fee_monthly_pct": P["late"],
        "max_annual_fee_increase_pct": P["fee_cap"] if P["fee_cap"] else "UNCAPPED",
        "liability_cap_usd": eff_vals["cap"],
        "customer_indemnity_excluded_from_cap": P["cust_indem_uncapped"],
        "termination_for_convenience": P["tfc"],
        "assignment": P["assign"],
        "provider_may_use_data_for_training": P["training"],
        "breach_notification_hours": eff_vals["breach_hours"] if P["breach_hours"] else "NOT_STATED",
        "governing_law_state": P["law"] or "NOT_STATED",
        "confidentiality_survival_years": P["conf_years"],
        "uptime_commitment_pct": P["uptime"],
        "sla_credits_sole_remedy": P["sla_sole"],
    }
    if P["auto_renew"]:
        d_now = eff_vals["nonrenew_days"]
        d_old = P["nonrenew_days"]
        if d_now != d_old or (amend and "nonrenew_days" in amend["changes"]):
            other = amend["changes"]["nonrenew_days"] if d_now == d_old else d_old
            lo, hi = sorted((d_now, other))
            notice = end - dt.timedelta(days=(lo + hi) // 2)  # between the two deadlines: the trap
        else:
            delta = rng.choice([-1, 1]) * rng.randint(4, 20)
            notice = end - dt.timedelta(days=d_now + delta)
        timely = (end - notice).days >= d_now
        answers["nonrenewal_notice_timely"] = timely
        extra_q.append(("nonrenewal_notice_timely", "boolean",
                        f"Customer delivered written notice of non-renewal to Provider on {notice.isoformat()}. Was that "
                        "notice timely to prevent the first automatic renewal?"))
    answers["drafting_error_sections"] = sorted(ctx.errors, key=_sec_key)

    questions = MSA_QUESTIONS + extra_q + [DRAFTING_Q]
    cats = _categories(answers, amend,
        field_map={"pay_days": "payment_terms_days", "cap": "liability_cap_usd",
                   "nonrenew_days": "nonrenewal_notice_days", "breach_hours": "breach_notification_hours"},
        risk_keys={"max_annual_fee_increase_pct", "customer_indemnity_excluded_from_cap", "termination_for_convenience",
                   "assignment", "provider_may_use_data_for_training", "sla_credits_sole_remedy"})
    return {
        "doc_id": f"msa-{seed}",
        "family": "msa",
        "title": "Master Subscription Agreement",
        "text": "\n\n".join(parts),
        "questions": questions,
        "answers": answers,
        "categories": cats,
        "meta": {"amendment": amend and {"status": amend["status"], "changes": list(amend["changes"])},
                 "errors": sorted(ctx.used)},
    }


DRAFTING_Q = ("drafting_error_sections", "list",
              "Section numbers (e.g. \"4.3\") of every section in the main agreement body that contains a drafting error "
              "of any of these kinds: (a) a number written in words that does not match the numeral next to it; (b) a "
              "cross-reference to a section number that does not exist in the document; (c) a reference to a company "
              "that is not a party to the agreement. Use [] if there are none.")


def _sec_key(s: str):
    return tuple(int(x) for x in s.split("."))


def _categories(answers, amend, field_map, risk_keys) -> dict:
    cats = {}
    changed = set(amend["changes"]) if amend else set()
    for k, v in answers.items():
        if k == "drafting_error_sections":
            cats[k] = "drafting_errors"
        elif k in ("nonrenewal_notice_timely", "severance_weeks_precedence"):
            cats[k] = "reasoning"
        elif v == "NOT_STATED":
            cats[k] = "not_stated"
        elif k in {field_map.get(f) for f in changed}:
            cats[k] = "amended" if amend["status"] == "executed" else "draft_trap"
        elif k in risk_keys:
            cats[k] = "risk_terms"
        else:
            cats[k] = "extraction"
    return cats


def _msa_long_exhibits() -> str:
    sev = [
        ("Severity 1", "Production service unavailable or materially degraded for all Users", "30 minutes", "Continuous until resolved"),
        ("Severity 2", "Significant feature unavailable with no reasonable workaround", "2 hours", "Every 4 hours"),
        ("Severity 3", "Partial loss of non-critical functionality or a reasonable workaround exists", "1 business day", "Daily"),
        ("Severity 4", "General question, documentation issue or enhancement request", "2 business days", "Weekly"),
    ]
    rows = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in sev)
    controls = [
        "Maintain a written information security program reviewed at least annually by senior management.",
        "Require multi-factor authentication for all administrative access to production systems.",
        "Encrypt Customer Data in transit using TLS 1.2 or higher and at rest using AES-256 or an equivalent standard.",
        "Restrict production access to personnel with a documented business need, reviewed at least quarterly.",
        "Maintain centralized logging of security-relevant events and retain such logs for at least one year.",
        "Perform vulnerability scanning of internet-facing systems at least monthly and remediate critical findings promptly.",
        "Engage an independent firm to perform penetration testing at least annually and share an executive summary on request.",
        "Maintain business continuity and disaster recovery plans, tested at least annually.",
        "Perform background checks on personnel with access to Customer Data, to the extent permitted by law.",
        "Provide security awareness training to all personnel upon hire and at least annually thereafter.",
        "Maintain an asset inventory of systems that store or process Customer Data.",
        "Segregate Customer Data from the data of Provider's other customers using logical access controls.",
        "Apply security patches to production systems in accordance with a documented patch management process.",
        "Use a secure software development lifecycle including code review and dependency scanning.",
        "Securely wipe or destroy media containing Customer Data before disposal or reuse.",
        "Maintain physical access controls at facilities hosting production systems, including badge access and visitor logs.",
        "Monitor production systems for anomalous activity and maintain an incident response plan with defined roles.",
        "Require subcontractors with access to Customer Data to implement controls substantially similar to these.",
    ]
    ctrl = "\n".join(f"{i}. {t}" for i, t in enumerate(controls, 1))
    return (
        "EXHIBIT B\nSUPPORT AND SERVICE LEVEL TERMS\n\n"
        "1. Support Channels. Provider shall provide support through its online portal and by telephone. Premium Support "
        "includes a designated technical account manager and quarterly service reviews.\n\n"
        "2. Response Targets. Provider shall use commercially reasonable efforts to meet the following initial response and "
        "update targets, measured from Provider's receipt of a properly submitted support request:\n\n"
        "| Severity | Description | Initial Response | Status Updates |\n|---|---|---|---|\n" + rows + "\n\n"
        "3. Customer Responsibilities. Customer shall designate up to five named support contacts, provide reasonably "
        "detailed descriptions of reported issues, and cooperate with Provider's reasonable diagnostic requests.\n\n"
        "4. Exclusions. Response targets do not apply to issues caused by Customer's systems, third-party products not "
        "provided by Provider, or use of the Services in violation of the Agreement or the Documentation.\n\n"
        "5. Maintenance. Provider shall use reasonable efforts to schedule maintenance outside of 8:00 a.m. to 6:00 p.m. in "
        "Customer's primary time zone on weekdays.\n\n"
        "EXHIBIT C\nINFORMATION SECURITY REQUIREMENTS\n\n"
        "Provider shall implement and maintain the following controls throughout the Term:\n\n" + ctrl
    )


# ======================================================================
#  Employment Agreement
# ======================================================================
EMP_QUESTIONS = [
    ("employer_name", "string", "Full legal name of the employer."),
    ("employee_name", "string", "Full name of the employee."),
    ("start_date", "date", "Employment start date."),
    ("job_title", "string", "Employee's job title currently in effect."),
    ("base_salary_usd", "number", "Annual base salary currently in effect, in US dollars."),
    ("bonus_target_pct", "number|NOT_STATED", "Target annual bonus as a percentage of base salary."),
    ("pto_days", "integer", "Days of paid time off per calendar year."),
    ("at_will", "boolean", "Is the employment at will?"),
    ("resignation_notice_days", "integer", "Days of prior written notice the employee must give to resign."),
    ("severance_weeks", "integer", "Weeks of base salary payable as severance on termination without Cause, after applying any order-of-precedence clause."),
    ("severance_requires_release", "boolean", "Is severance conditioned on the employee signing a release of claims?"),
    ("noncompete_months", "integer|NOT_STATED", "Duration of the post-employment non-compete, in months."),
    ("nonsolicit_months", "integer", "Duration of the post-employment non-solicitation covenant, in months."),
    ("ip_assignment_includes_prior_inventions", "boolean", "Does the invention assignment purport to cover inventions conceived before employment began?"),
    ("mandatory_arbitration", "boolean", "Must employment disputes be resolved by binding arbitration?"),
    ("class_action_waiver", "boolean", "Does the agreement contain a class/collective action waiver?"),
    ("governing_law_state", "string|NOT_STATED", "US state whose law governs the agreement (state name only)."),
]

TITLES = [("Senior Data Engineer", "Principal Data Engineer", "Chief Technology Officer"),
          ("Director of Clinical Operations", "Senior Director of Clinical Operations", "Chief Operating Officer"),
          ("Regional Sales Manager", "Director of Sales", "Chief Revenue Officer"),
          ("Staff Software Engineer", "Senior Staff Software Engineer", "Vice President of Engineering"),
          ("Compliance Manager", "Head of Compliance", "General Counsel"),
          ("Product Manager", "Senior Product Manager", "Chief Product Officer")]


def generate_employment(seed: int, size: str = "standard") -> dict:
    rng = random.Random(f"emp-{seed}")
    employer = rng.choice(COMPANIES)
    employee = rng.choice(PEOPLE)
    title, promoted, boss = rng.choice(TITLES)
    estate = rng.choice(list(STATES))
    eff = dt.date(2023, 1, 1) + dt.timedelta(days=rng.randint(0, 1000))
    start = eff + dt.timedelta(days=rng.randint(7, 45))
    P = {
        "salary": rng.choice([92_000, 118_500, 135_000, 164_000, 189_000, 215_000, 248_000]),
        "bonus": rng.choice([10, 15, 20, 25, None]),
        "pto": rng.choice([15, 18, 20, 25]),
        "at_will": rng.random() < 0.7,
        "fixed_years": rng.choice([2, 3]),
        "resign_days": rng.choice([14, 30, 60]),
        "sev_weeks": rng.choice([4, 8, 12, 26]),
        "sev_release": rng.random() < 0.7,
        "exhibit_b": rng.random() < 0.5,
        "nc_months": rng.choice([6, 12, 18, 24, None]),
        "nc_geo": rng.choice(["anywhere in the United States", "within fifty (50) miles of any office of the Company",
                              "anywhere in the world"]),
        "ns_months": rng.choice([6, 12, 18, 24]),
        "ip_prior": rng.random() < 0.4,
        "arbitration": rng.random() < 0.6,
        "class_waiver": rng.random() < 0.6,
        "law": rng.choice(list(STATES) + [None]),
        "venue_state": rng.choice(list(STATES)),
    }
    P["class_waiver"] = P["class_waiver"] and P["arbitration"]
    P["exhibit_weeks"] = rng.choice([w for w in (2, 6, 10, 16, 20, 52) if w != P["sev_weeks"]])
    P["exhibit_controls"] = rng.random() < 0.5
    amend = None
    if rng.random() < 0.6:
        status = "draft" if rng.random() < 0.3 else "executed"
        cand = ["salary", "title"] + (["nc_months"] if P["nc_months"] else [])
        changes = {}
        for f in rng.sample(cand, rng.randint(1, len(cand))):
            if f == "salary":
                changes[f] = int(round(P["salary"] * rng.choice([1.06, 1.1, 1.15]), -3))
            elif f == "title":
                changes[f] = promoted
            elif f == "nc_months":
                changes[f] = rng.choice([m for m in (3, 6, 9, 12) if m < P["nc_months"]] or [3])
        amend = {"status": status, "changes": changes, "date": start + dt.timedelta(days=rng.randint(150, 500))}

    numeral_sites = ["expenses", "cause_cure", "return_property", "notice_address"]
    xref_sites = ["cause_ref", "covenant_ref", "release_ref"]
    party_sites = ["duties", "benefits", "ip_party"]
    plan = pick_errors(rng, numeral_sites, xref_sites, party_sites, n_articles=10)
    ctx = Ctx(plan, "the Company")

    def term(c):
        if P["at_will"]:
            return ("Employee's employment with the Company is \"at will\", meaning that either Employee or the Company may "
                    "terminate the employment relationship at any time, with or without Cause, subject only to the notice "
                    f"and severance provisions of Article {c.art['termination']}. No oral or written statement by any "
                    "Company representative alters the at-will nature of Employee's employment, except a written agreement "
                    "signed by the Company's Chief Executive Officer that expressly does so.")
        return (f"The term of Employee's employment under this Agreement begins on the Start Date and continues for "
                f"{c.n(P['fixed_years'], 'years')} (the \"Employment Period\"), unless earlier terminated in accordance "
                f"with Article {c.art['termination']}. Employee's employment during the Employment Period is not at will "
                "and may be terminated by the Company only as provided in this Agreement.")

    def severance(c):
        s = (f"If the Company terminates Employee's employment without Cause, the Company shall pay Employee severance equal "
             f"to {c.n(P['sev_weeks'], 'weeks')} of Base Salary, payable in installments on the Company's regular payroll "
             "schedule")
        if P["exhibit_b"]:
            s += ", as further described in Exhibit B"
        s += "."
        if P["sev_release"]:
            s += (" Payment of severance is conditioned on Employee's execution, and non-revocation within the applicable "
                  "revocation period, of a general release of claims in favor of the Company in a form provided by the "
                  "Company, and on Employee's continued compliance with Articles "
                  f"{c.art['conf']}, {c.art['ip']} and {c.art['cov']}.")
        else:
            s += (" Severance is payable whether or not Employee executes any release of claims, provided that Employee "
                  f"remains in compliance with Articles {c.art['conf']}, {c.art['ip']} and {c.art['cov']}.")
        return s

    def ip(c):
        to = c.party("ip_party")
        if P["ip_prior"]:
            return (f"Employee hereby assigns to {to} all right, title and interest in and to any inventions, works of "
                    "authorship, developments, designs, improvements and ideas, whether or not patentable (collectively, "
                    "\"Inventions\"), that Employee has conceived, developed or reduced to practice, alone or jointly with "
                    "others, at any time before or during Employee's employment, whether or not during working hours, that "
                    "relate in any way to the actual or anticipated business, research or development of the Company.")
        return (f"Employee hereby assigns to {to} all right, title and interest in and to any inventions, works of "
                "authorship, developments, designs, improvements and ideas, whether or not patentable (collectively, "
                "\"Inventions\"), that Employee conceives, develops or reduces to practice, alone or jointly with others, "
                "during the period of Employee's employment and that relate to the business of the Company or result from "
                "work performed for the Company. Inventions that Employee developed before the Start Date and that are "
                "listed in Exhibit A (\"Prior Inventions\") are excluded from this assignment and remain Employee's "
                "property. This Section does not apply to any Invention that Employee develops entirely on Employee's own "
                "time without using the Company's equipment, supplies, facilities or confidential information, and that "
                "does not relate to the Company's business.")

    def disputes(c):
        if P["arbitration"]:
            s = ("Any dispute, claim or controversy arising out of or relating to Employee's employment or this Agreement, "
                 "including claims of discrimination, harassment or wrongful termination, shall be resolved exclusively by "
                 "final and binding arbitration before a single neutral arbitrator under the employment arbitration rules of "
                 "a nationally recognized arbitration provider then in effect. The Company shall pay all arbitration fees in "
                 "excess of the filing fee Employee would pay in court. Judgment on the award may be entered in any court of "
                 "competent jurisdiction. Nothing in this Section prevents either party from seeking temporary injunctive "
                 f"relief in court to enforce Article {c.art['cov']}.")
            if P["class_waiver"]:
                s += (" Claims may be brought only in an individual capacity, and not as a plaintiff or class member in any "
                      "purported class, collective or representative proceeding.")
            return s
        vs = P["venue_state"]
        return (f"Any action arising out of or relating to this Agreement or Employee's employment shall be brought "
                f"exclusively in the state or federal courts located in {STATES[vs]}, {vs}, and each party consents to the "
                "personal jurisdiction of those courts. Each party waives trial by jury to the extent permitted by law.")

    def precedence(c):
        controller = "the terms of the applicable Exhibit" if P["exhibit_controls"] else "the body of this Agreement"
        return ("This Agreement, together with its Exhibits, constitutes the entire agreement between Employee and the "
                "Company regarding its subject matter and supersedes any offer letter, term sheet or prior discussion. In "
                f"the event of any conflict between the body of this Agreement and any Exhibit, {controller} shall control.")

    arts = [
        Art("position", "Position and Duties", [
            Sec("e_pos", "Position", lambda c: f"The Company shall employ Employee as {title}, reporting to the Company's {boss}. Employee's employment under this Agreement shall commence on {long_date(start)} (the \"Start Date\")."),
            Sec("e_duties", "Duties", lambda c: f"Employee shall devote substantially all of Employee's business time, attention and skill to the business of the Company and shall perform the duties customarily associated with Employee's position, together with such other duties consistent with that position as may be assigned by {c.party('duties')} from time to time. Employee shall comply with the Company's written policies as in effect from time to time."),
            Sec("e_loc", "Location", lambda c: f"Employee's principal place of work shall be the Company's office in {rng.choice(CITIES)}, subject to reasonable business travel and to any hybrid work arrangement approved in writing by the Company."),
        ]),
        Art("comp", "Compensation", [
            Sec("e_salary", "Base Salary", lambda c: f"The Company shall pay Employee an annual base salary of {money(P['salary'])} (the \"Base Salary\"), payable in accordance with the Company's standard payroll practices and subject to applicable withholdings. The Base Salary shall be reviewed annually and may be increased, but not decreased, at the Company's discretion."),
        ] + ([Sec("e_bonus", "Annual Bonus", lambda c: f"For each calendar year during the term of employment, Employee shall be eligible to earn an annual performance bonus with a target amount equal to {pct_text(P['bonus'])} of the Base Salary, based on the achievement of individual and Company objectives established by the Company. Any bonus is payable no later than March 15 of the following year, and Employee must be employed on the payment date to earn it.")] if P["bonus"] else []) + [
            Sec("e_exp", "Business Expenses", lambda c: f"The Company shall reimburse Employee for reasonable and necessary business expenses incurred in performing Employee's duties, in accordance with Company policy, provided that Employee submits appropriate documentation within {c.n(30, site='expenses')} after the expense is incurred."),
        ]),
        Art("benefits", "Benefits", [
            Sec("e_plans", "Benefit Plans", lambda c: f"Employee shall be eligible to participate in the employee benefit plans maintained by {c.party('benefits')} for similarly situated employees, subject to the terms and eligibility requirements of those plans. The Company may amend or terminate any benefit plan at any time."),
            Sec("e_pto", "Paid Time Off", lambda c: f"Employee shall accrue {c.n(P['pto'])} of paid time off per calendar year, prorated for any partial year, to be scheduled with reasonable advance notice and in accordance with Company policy."),
        ]),
        Art("term", "Term of Employment", [
            Sec("e_term", "At-Will Employment" if P["at_will"] else "Employment Period", term),
        ]),
        Art("termination", "Termination", [
            Sec("e_cause", "Termination for Cause", lambda c: f"The Company may terminate Employee's employment for Cause upon written notice. \"Cause\" means Employee's (a) conviction of, or plea of no contest to, a felony; (b) fraud, embezzlement or willful misconduct in connection with Employee's duties; (c) material breach of Article {c.art['conf']} or Section {c.ref('e_ip', site='cause_ref')}; or (d) material breach of any other provision of this Agreement that, if curable, is not cured within {c.n(15, site='cause_cure')} after written notice from the Company describing the breach."),
            Sec("e_sev", "Termination Without Cause; Severance", severance),
            Sec("e_resign", "Resignation", lambda c: f"Employee may resign upon at least {c.n(P['resign_days'])} prior written notice to the Company. The Company may waive all or part of the notice period, in which case the Company shall pay Employee's Base Salary for the waived portion of the notice period. A resignation is not a termination without Cause for purposes of Section {c.ref('e_sev', site='release_ref')}."),
            Sec("e_return", "Return of Property", lambda c: f"Upon termination of employment for any reason, Employee shall return to the Company all Company property, documents, devices and Confidential Information in Employee's possession within {c.n(5, site='return_property')}."),
        ]),
        Art("conf", "Confidentiality", [
            Sec("e_conf", "Confidential Information", lambda c: "Employee shall hold in strict confidence, and shall not use or disclose except as required to perform Employee's duties, any non-public information of the Company or its customers, including trade secrets, business plans, customer lists, pricing, source code, financial information and personnel information (\"Confidential Information\"). This obligation continues during and after employment for as long as the information remains confidential."),
            Sec("e_protected", "Protected Activity", lambda c: "Nothing in this Agreement prohibits Employee from reporting possible violations of law to any governmental agency, participating in any government investigation, or discussing wages or working conditions as permitted by law. Under 18 U.S.C. § 1833(b), Employee will not be held criminally or civilly liable under any federal or state trade secret law for disclosing a trade secret in confidence to a government official or an attorney solely for the purpose of reporting or investigating a suspected violation of law, or in a complaint or other document filed under seal in a lawsuit."),
        ]),
        Art("ip", "Intellectual Property", [
            Sec("e_ip", "Assignment of Inventions", ip),
            Sec("e_ip_assist", "Further Assurances", lambda c: "Employee shall, during and after employment, execute all documents and take all lawful actions reasonably requested by the Company, at the Company's expense, to perfect, register and enforce the Company's rights in the Inventions."),
        ]),
        Art("cov", "Restrictive Covenants", ([
            Sec("e_nc", "Non-Competition", lambda c: f"During Employee's employment and for {c.n(P['nc_months'], 'months')} following the termination of employment for any reason (the \"Non-Compete Period\"), Employee shall not, directly or indirectly, own, manage, operate, be employed by or provide services to any business that competes with the business of the Company, {P['nc_geo']}.")] if P["nc_months"] else []) + [
            Sec("e_ns", "Non-Solicitation", lambda c: f"During Employee's employment and for {c.n(P['ns_months'], 'months')} following the termination of employment for any reason, Employee shall not, directly or indirectly, solicit or induce any employee or contractor of the Company to leave the Company, or solicit any customer of the Company with whom Employee had material contact during the last twelve (12) months of employment for the purpose of providing competing products or services."),
            Sec("e_reason", "Reasonableness", lambda c: f"Employee agrees that the restrictions in this Article {c.art['cov']} are reasonable and necessary to protect the Company's legitimate business interests. If a court finds any restriction in Section {c.ref('e_ns', site='covenant_ref')} or elsewhere in this Article unenforceable, the court may modify it to the minimum extent necessary to make it enforceable."),
        ]),
        Art("disp", "Dispute Resolution", [
            Sec("e_disp", "Arbitration" if P["arbitration"] else "Jurisdiction and Venue", disputes),
        ]),
        Art("gen", "General Provisions", ([
            Sec("e_law", "Governing Law", lambda c: f"This Agreement shall be governed by and construed in accordance with the laws of the State of {P['law']}, without regard to its conflict of laws principles.")] if P["law"] else []) + [
            Sec("e_entire", "Entire Agreement; Order of Precedence", precedence),
            Sec("e_amend", "Amendment", lambda c: "This Agreement may be amended or modified only by a written instrument signed by Employee and an authorized officer of the Company."),
            Sec("e_assign", "Assignment", lambda c: "The Company may assign this Agreement to any successor to all or substantially all of its business or assets. Employee may not assign this Agreement, which is personal to Employee."),
            Sec("e_notices", "Notices", lambda c: f"Notices under this Agreement shall be in writing and delivered personally, by overnight courier or by email to the addresses on file with the Company. Either party may change its notice address by giving {c.n(10, site='notice_address')} prior written notice to the other."),
            Sec("e_sevr", "Severability; Counterparts", lambda c: "If any provision of this Agreement is held invalid or unenforceable, the remaining provisions shall remain in full force and effect. This Agreement may be executed in counterparts, including by electronic signature."),
        ]),
    ]
    body = assemble(arts, ctx)
    signer = rng.choice([p for p in PEOPLE if p != employee])
    preamble = (
        "EMPLOYMENT AGREEMENT\n\n"
        f"This Employment Agreement (this \"Agreement\") is entered into as of {long_date(eff)} by and between {employer}, a "
        f"{estate} entity (the \"Company\"), and {employee} (\"Employee\").\n\n"
        "The Company desires to employ Employee, and Employee desires to be employed by the Company, on the terms set forth "
        "below. In consideration of the mutual promises in this Agreement, the parties agree as follows:"
    )
    sig = ("IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.\n\n"
           f"COMPANY: {employer}\n\nBy: /s/ {signer}\nName: {signer}\nTitle: Chief Executive Officer\n\n"
           f"EMPLOYEE:\n\n/s/ {employee}\n{employee}")
    inventions = rng.choice([
        "None.",
        "1. A method for compressing time-series sensor data, developed in 2019 (unpatented).\n2. Personal open-source "
        "project \"ledgerlite\", a command-line budgeting tool.",
        "1. Provisional patent application titled \"Adaptive Scheduling of Clinical Staff\" (filed 2021).",
    ])
    parts = [preamble, body, sig, f"EXHIBIT A\nPRIOR INVENTIONS\n\n{inventions}"]
    if P["exhibit_b"]:
        parts.append(
            "EXHIBIT B\nSEVERANCE TERMS\n\n"
            "1. Severance Amount. Upon a termination of Employee's employment by the Company without Cause, Employee shall "
            f"receive severance equal to {words(P['exhibit_weeks'])} ({P['exhibit_weeks']}) weeks of Base Salary.\n\n"
            "2. Benefits Continuation. If Employee timely elects continuation coverage under the Company's group health plan, "
            "the Company shall pay the employer portion of the premiums for the same number of weeks as the severance period.\n\n"
            "3. Timing. Severance installments shall begin on the first regular payroll date following the date on which all "
            "conditions to payment have been satisfied.")
    if size == "long":
        parts.append(_emp_long_exhibit())
    eff_vals = {"salary": P["salary"], "title": title, "nc_months": P["nc_months"]}
    if amend:
        lines, idx = [], 1
        for f, new in amend["changes"].items():
            if f == "salary":
                lines.append(f"{idx}. Section {ctx.num['e_salary']} of the Agreement is amended by deleting \"{money(P['salary'])}\" "
                             f"and replacing it with \"{money(new)}\", effective as of the date of this Amendment.")
            elif f == "title":
                lines.append(f"{idx}. Section {ctx.num['e_pos']} of the Agreement is amended by deleting \"{title}\" and replacing "
                             f"it with \"{new}\".")
            elif f == "nc_months":
                lines.append(f"{idx}. In Section {ctx.num['e_nc']} of the Agreement, the words \"{words(P['nc_months'])} "
                             f"({P['nc_months']}) months\" are replaced with \"{words(new)} ({new}) months\".")
            idx += 1
        lines.append(f"{idx}. Except as expressly modified by this Amendment, the Agreement remains in full force and effect.")
        executed = amend["status"] == "executed"
        head = "FIRST AMENDMENT TO EMPLOYMENT AGREEMENT"
        if not executed:
            head = "DRAFT - FOR DISCUSSION PURPOSES ONLY - NOT EXECUTED\n\n" + head + " (PROPOSED)"
        sigs = (f"COMPANY: {employer}\n\nBy: /s/ {signer}\nName: {signer}\nTitle: Chief Executive Officer\n"
                f"Date: {long_date(amend['date'])}\n\nEMPLOYEE:\n\n/s/ {employee}\n{employee}\nDate: {long_date(amend['date'])}"
                if executed else
                f"COMPANY: {employer}\n\nBy: ______________________\nName: ____________________\nTitle: ___________________\n\n"
                "EMPLOYEE:\n\n______________________")
        parts.append(
            f"{head}\n\nThis First Amendment (this \"Amendment\") to the Employment Agreement dated as of {long_date(eff)} "
            f"between {employer} (the \"Company\") and {employee} (\"Employee\") (the \"Agreement\") is "
            + ("made" if executed else "proposed to be made") + f" as of {long_date(amend['date'])}.\n\n"
            + "\n\n".join(lines) + "\n\n" + sigs)
        if executed:
            eff_vals.update(amend["changes"])

    sev = P["exhibit_weeks"] if (P["exhibit_b"] and P["exhibit_controls"]) else P["sev_weeks"]
    answers = {
        "employer_name": employer,
        "employee_name": employee,
        "start_date": start.isoformat(),
        "job_title": eff_vals["title"],
        "base_salary_usd": eff_vals["salary"],
        "bonus_target_pct": P["bonus"] if P["bonus"] else "NOT_STATED",
        "pto_days": P["pto"],
        "at_will": P["at_will"],
        "resignation_notice_days": P["resign_days"],
        "severance_weeks": sev,
        "severance_requires_release": P["sev_release"],
        "noncompete_months": eff_vals["nc_months"] if P["nc_months"] else "NOT_STATED",
        "nonsolicit_months": P["ns_months"],
        "ip_assignment_includes_prior_inventions": P["ip_prior"],
        "mandatory_arbitration": P["arbitration"],
        "class_action_waiver": P["class_waiver"],
        "governing_law_state": P["law"] or "NOT_STATED",
        "drafting_error_sections": sorted(ctx.errors, key=_sec_key),
    }
    cats = _categories(answers, amend,
                       field_map={"salary": "base_salary_usd", "title": "job_title", "nc_months": "noncompete_months"},
                       risk_keys={"at_will", "severance_requires_release", "ip_assignment_includes_prior_inventions",
                                  "mandatory_arbitration", "class_action_waiver"})
    if P["exhibit_b"]:
        cats["severance_weeks"] = "precedence"
    return {
        "doc_id": f"emp-{seed}",
        "family": "employment",
        "title": "Employment Agreement",
        "text": "\n\n".join(parts),
        "questions": EMP_QUESTIONS + [DRAFTING_Q],
        "answers": answers,
        "categories": cats,
        "meta": {"amendment": amend and {"status": amend["status"], "changes": list(amend["changes"])},
                 "errors": sorted(ctx.used), "exhibit_b": P["exhibit_b"], "exhibit_controls": P["exhibit_controls"]},
    }


def _emp_long_exhibit() -> str:
    items = [
        ("Workplace Conduct", "Employees must treat colleagues, customers and partners with respect and must not engage in harassment, discrimination or retaliation of any kind."),
        ("Conflicts of Interest", "Employees must disclose to their manager any outside activity, investment or relationship that could reasonably create an actual or apparent conflict with the Company's interests."),
        ("Gifts and Entertainment", "Employees may not accept gifts or entertainment of more than nominal value from any current or prospective vendor or customer without written approval from the Compliance team."),
        ("Information Security", "Employees must protect Company systems and data, use only approved devices and software, report suspected security incidents immediately, and never share passwords or access credentials."),
        ("Use of Company Assets", "Company equipment, accounts and resources are provided for business purposes; limited personal use is permitted if it does not interfere with work or violate any policy."),
        ("Social Media", "Employees must not disclose Confidential Information on social media and must make clear that any personal views expressed are their own and not those of the Company."),
        ("Anti-Bribery", "Employees must never offer, promise, give or accept anything of value to improperly influence any business decision or government official."),
        ("Records Management", "Employees must retain business records in accordance with the Company's retention schedule and must not destroy records that are subject to a legal hold."),
        ("Health and Safety", "Employees must follow all safety procedures, report unsafe conditions and injuries promptly, and must not work under the influence of alcohol or illegal drugs."),
        ("Reporting Concerns", "Employees are encouraged to raise concerns with their manager, Human Resources or the confidential ethics line, and the Company prohibits retaliation against anyone who reports a concern in good faith."),
    ]
    body = "\n\n".join(f"{i}. {h}. {t}" for i, (h, t) in enumerate(items, 1))
    return ("EXHIBIT C\nCODE OF CONDUCT SUMMARY (FOR ACKNOWLEDGMENT ONLY)\n\n"
            "This summary is provided for convenience and does not modify the Agreement.\n\n" + body)


def generate(seed: int, size: str = "standard") -> dict:
    return generate_msa(seed, size) if seed % 2 == 1 else generate_employment(seed, size)
