"""Level 2 - document templates.

Slot syntax:  {NAME}  {NAME:option}  {NAME#2}  {NAME:option#2}

* NAME is either an entity label from labels.py (gets annotated), or
  FIRST_NAME (annotated as PERSON), or an unlabelled distractor such as
  {INVOICE_NO}, {ORDER_ID} or {FAKE_TFN} (see synth.DISTRACTORS).
* :option passes a setting to the generator, e.g. {AU_PHONE:mobile},
  {AU_DRIVER_LICENCE:VIC}, {AU_MEDICARE:irn}, {PERSON:surname_first}.
* #2 means "a second person / a second value". Within one document the
  same slot always gets the same value, and {PERSON}, {FIRST_NAME} and
  {EMAIL} all describe the same person, so documents stay consistent.

`cue=True` means the identifiers are introduced by cue words ("TFN:",
"ABN", "Medicare No"). `cue=False` templates show bare numbers, so the
model can't get away with only learning the cue words.

Templates are the unit of the train/val/test split (see build_dataset.py),
so add new ones freely - more templates means less template overfitting.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    id: str
    doc_type: str
    cue: bool
    text: str


T = Template

PII_TEMPLATES: tuple[Template, ...] = (
    # --- payslips ---------------------------------------------------------
    T("payslip_01", "payslip", True,
      "{COMPANY}\nPAYSLIP - Pay period ending {DATE}\n\n"
      "Employee: {PERSON}\nEmployee address: {AU_ADDRESS}\n"
      "Tax File Number: {AU_TFN}\nEmployer ABN: {AU_ABN}\n\n"
      "Gross pay: {AMOUNT}\nHours worked: {HOURS}\n"
      "Paid to BSB {AU_BSB}, account {AU_BANK_ACCOUNT}\nPayslip reference: {REF_NO}"),
    T("payslip_02", "payslip", False,
      "{PERSON} | {AU_TFN} | {AU_BSB} {AU_BANK_ACCOUNT} | Net {AMOUNT} | {DATE}"),

    # --- employee onboarding ---------------------------------------------
    T("onboard_01", "onboarding_form", True,
      "NEW EMPLOYEE DETAILS\nFull name: {PERSON}\nDate of birth: {DATE_OF_BIRTH}\n"
      "Residential address: {AU_ADDRESS}\nMobile: {AU_PHONE:mobile}\nEmail: {EMAIL}\n"
      "TFN: {AU_TFN}\nBank: BSB {AU_BSB} Acc {AU_BANK_ACCOUNT}\nStart date: {DATE}"),
    T("onboard_02", "email", False,
      "Hi {FIRST_NAME#2},\n\nI've filled in the onboarding form. My details are below "
      "in case the upload didn't work:\n{PERSON}\n{AU_ADDRESS}\n{AU_PHONE}\n{AU_TFN}\n\n"
      "Thanks,\n{FIRST_NAME}"),
    T("onboard_03", "onboarding_form", True,
      "Super fund nomination - member {PERSON}, born {DATE_OF_BIRTH}, tax file no. "
      "{AU_TFN}. Employer reference {REF_NO}."),

    # --- invoices and quotes ---------------------------------------------
    T("invoice_01", "invoice", True,
      "TAX INVOICE\n{COMPANY}\nABN {AU_ABN}\nACN {AU_ACN}\nPhone {AU_PHONE:landline}\n"
      "Email {EMAIL}\n\nInvoice no: {INVOICE_NO}\nDate: {DATE}\n"
      "Bill to: {PERSON#2}, {AU_ADDRESS#2}\n\nTotal (inc. GST): {AMOUNT}\n"
      "Pay to BSB {AU_BSB} Account {AU_BANK_ACCOUNT}"),
    T("invoice_02", "invoice", False,
      "{COMPANY} ({AU_ABN}) - Quote {INVOICE_NO} for {PERSON}, valid until {DATE}. "
      "Call {AU_PHONE} with any questions."),
    T("invoice_03", "email", True,
      "Hi {FIRST_NAME}, please find attached invoice {INVOICE_NO} for {AMOUNT}. "
      "Our Australian Business Number is {AU_ABN}. Payment details: BSB {AU_BSB}, "
      "account number {AU_BANK_ACCOUNT}. Regards, {PERSON#2}"),
    T("invoice_04", "invoice", True,
      "Sole trader: {PERSON}\nABN: {AU_ABN}\nInvoice #{INVOICE_NO}\n"
      "Customer order {ORDER_ID}\nAmount due {AMOUNT} by {DATE}"),

    # --- health / Medicare -----------------------------------------------
    T("medicare_01", "health_form", True,
      "PATIENT REGISTRATION\nName: {PERSON}\nDOB: {DATE_OF_BIRTH}\n"
      "Medicare No: {AU_MEDICARE}\nPhone: {AU_PHONE}\nAddress: {AU_ADDRESS}\n"
      "Emergency contact: {PERSON#2} {AU_PHONE#2}"),
    T("medicare_02", "sms", False,
      "Booking confirmed for {PERSON} on {DATE} at {TIME}. Please bring your card "
      "({AU_MEDICARE}) and arrive 10 minutes early."),
    T("medicare_03", "health_form", True,
      "Medicare claim: patient {PERSON}, card number {AU_MEDICARE:irn}, date of "
      "service {DATE}, amount {AMOUNT}, reference {REF_NO}."),
    T("medicare_04", "chat", True,
      "hey can u update my medicare its {AU_MEDICARE} and dob is {DATE_OF_BIRTH}"),

    # --- banking ------------------------------------------------------------
    T("bank_01", "email", True,
      "Subject: Payment received\n\nDear {PERSON},\n\nWe received {AMOUNT} into account "
      "{AU_BSB} {AU_BANK_ACCOUNT} on {DATE}. Transaction ID: {ORDER_ID}.\n\n"
      "If this wasn't you, call us on {AU_PHONE:landline}."),
    T("bank_02", "bank_transfer", True,
      "Transfer {AMOUNT} to {PERSON#2}\nBSB: {AU_BSB}\nAccount: {AU_BANK_ACCOUNT}\n"
      "Description: rent {DATE}\nReceipt: {REF_NO}"),
    T("bank_03", "chat", False,
      "Mate, can you send the money to {AU_BSB} / {AU_BANK_ACCOUNT}? Name's {PERSON}. Cheers"),

    # --- rental and identity --------------------------------------------
    T("rental_01", "rental_application", True,
      "RENTAL APPLICATION\nApplicant: {PERSON}\nCurrent address: {AU_ADDRESS}\n"
      "Mobile: {AU_PHONE:mobile}\nEmail: {EMAIL}\nLicence state: VIC\n"
      "Licence no: {AU_DRIVER_LICENCE:VIC}\nPassport: {AU_PASSPORT}\n"
      "Reference: {PERSON#2}, {AU_PHONE#2}"),
    T("rental_02", "email", True,
      "Hi, I'm {PERSON} and I'd like to apply for the apartment. My NSW licence number "
      "is {AU_DRIVER_LICENCE:NSW} and you can reach me on {AU_PHONE}. "
      "Currently living at {AU_ADDRESS}."),
    T("rental_03", "id_check", False,
      "ID check - {PERSON}, {AU_DRIVER_LICENCE:QLD} (QLD), {DATE_OF_BIRTH}"),
    T("rental_04", "id_check", True,
      "Passport number {AU_PASSPORT}, expiry {DATE}. Full name as on passport: "
      "{PERSON:surname_first}"),
    T("identity_01", "email", True,
      "Identity verification: please upload a photo of your passport ({AU_PASSPORT}) "
      "or driver licence ({AU_DRIVER_LICENCE}). Account holder: {PERSON}."),
    T("travel_01", "booking", True,
      "Booking for {PERSON:surname_first}\nPassport {AU_PASSPORT}\nDOB {DATE_OF_BIRTH}\n"
      "Contact {AU_PHONE} / {EMAIL}\nBooking ref {REF_NO}"),
    T("passport_chat_01", "chat", True,
      "my passport number is {AU_PASSPORT} not the one on file, can you fix it? "
      "- {FIRST_NAME}"),

    # --- customer support -------------------------------------------------
    T("support_01", "chat", True,
      "[{TIME#1}] Agent {FIRST_NAME#2}: Can I get your full name and date of birth to verify?\n"
      "[{TIME#1}] Customer: {PERSON}, {DATE_OF_BIRTH}\n"
      "[{TIME#2}] Agent {FIRST_NAME#2}: Thanks. And the best number to call you back?\n"
      "[{TIME#2}] Customer: {AU_PHONE}"),
    T("support_02", "ticket", True,
      "customer says the TFN on file ({FAKE_TFN}) has a typo, correct TFN is {AU_TFN}. "
      "ticket {REF_NO}"),
    T("support_03", "chat", False,
      "Order {ORDER_ID} hasn't arrived. Ship to {AU_ADDRESS} please, my email is {EMAIL}"),
    T("support_04", "sms", False,
      "pls call me back on {AU_PHONE:mobile} re my account, {PERSON}"),

    # --- tax letters ------------------------------------------------------
    T("tax_01", "letter", True,
      "Our reference: {REF_NO}\n\n{PERSON}\n{AU_ADDRESS:multi_line}\n\nDear {FIRST_NAME},\n\n"
      "Your tax file number {AU_TFN} has been linked to the business with ABN {AU_ABN}. "
      "If you have questions, contact your tax agent."),
    T("tax_02", "letter", True,
      "Notice of assessment for {PERSON} (TFN {AU_TFN}) for the year ended 30 June. "
      "Amount payable: {AMOUNT}. Due {DATE}."),

    # --- companies ------------------------------------------------------------
    T("company_01", "company_extract", True,
      "Company extract: {COMPANY}, ACN {AU_ACN}, ABN {AU_ABN}. Director: {PERSON}, "
      "born {DATE_OF_BIRTH}, residing at {AU_ADDRESS}."),
    T("company_02", "company_extract", False,
      "Registered: {COMPANY} - {AU_ACN} - {AU_ADDRESS}"),
    T("supplier_01", "onboarding_form", True,
      "Supplier onboarding\nCompany: {COMPANY}\nAustralian Company Number: {AU_ACN}\n"
      "Contact person: {PERSON}\nPhone: {AU_PHONE:landline}"),

    # --- SMS / personal ---------------------------------------------------
    T("sms_01", "sms", False,
      "Hi {FIRST_NAME}, your parcel {TRACKING} arrives {DATE}. Reply STOP to opt out."),
    T("sms_02", "sms", False,
      "{FIRST_NAME}, it's {FIRST_NAME#2}. New number - {AU_PHONE:mobile}. Save it!"),
    T("cv_01", "resume", False,
      "{PERSON}\n{AU_PHONE:mobile} | {EMAIL} | {AU_ADDRESS}\n\nPROFILE\n"
      "Motivated professional with experience at {COMPANY}."),

    # --- bare lists (no cue words at all) ----------------------------------
    T("list_01", "list", False,
      "{PERSON}\n{DATE_OF_BIRTH}\n{AU_MEDICARE}\n{AU_PHONE}"),
    T("list_02", "list", False,
      "{PERSON}, {AU_TFN}, {AU_ABN}"),
)


# Documents with NO labelled PII. Several deliberately mention TFN / ABN /
# Medicare, or contain checksum-failing lookalikes, so the model learns
# that cue words or digit runs alone are not enough.
NEGATIVE_TEMPLATES: tuple[Template, ...] = (
    T("neg_01", "invoice", False,
      "Invoice {INVOICE_NO} from {COMPANY}: {AMOUNT} due {DATE}. Order ref {ORDER_ID}."),
    T("neg_02", "sms", False,
      "Your order {ORDER_ID} has shipped. Tracking number {TRACKING}. "
      "Estimated delivery {DATE}."),
    T("neg_03", "email", True,
      "My ABN is still pending, I'll send it through once it's approved."),
    T("neg_04", "notice", True,
      "Reminder: never share your TFN or Medicare number by email. "
      "Reference {FAKE_TFN} is a case number, not a tax file number."),
    T("neg_05", "email", False,
      "Meeting moved to {DATE} at {TIME}. Dial-in code {REF_NO}."),
    T("neg_06", "receipt", False,
      "Receipt {REF_NO}\n{COMPANY}\nTotal {AMOUNT}\nCard ending {CARD_LAST4}"),
    T("neg_07", "statement", False,
      "Customer number {CUSTOMER_NO}, account balance {AMOUNT} as at {DATE}."),
    T("neg_08", "ticket", True,
      "Note: ABN {FAKE_ABN} failed validation - please re-check with the supplier."),
    T("neg_09", "health_form", True,
      "The Medicare number entered ({FAKE_MEDICARE}) is invalid. Please try again."),
    T("neg_10", "email", True,
      "Please provide your tax file number on the attached form. "
      "Do not include it in this email."),
)

# ----------------------------------------------------------------------
# Expansion (added after Levels 5-6 showed that some labels had only one
# narrow training context, e.g. no training licence ever had the word
# "licence" near it, and training emails only appeared at the end of a
# document). Goals: every label in 18+ templates; the same label with
# different cue wordings, with no cue at all, and at the start, middle and
# end of documents and form lines.
# ----------------------------------------------------------------------

EXTRA_PII_TEMPLATES: tuple[Template, ...] = (
    # --- payroll and tax ----------------------------------------------------
    T("payroll_03", "email", True,
      "Hi payroll team,\n\nPlease update my bank details to BSB {AU_BSB} and account "
      "{AU_BANK_ACCOUNT}. My TFN is {AU_TFN} if you need it.\n\n{PERSON}\n{EMAIL}"),
    T("payroll_04", "onboarding_form", True,
      "TFN DECLARATION\nSurname, given names: {PERSON:surname_first}\nTax file number: {AU_TFN}\n"
      "Home address: {AU_ADDRESS}\nDate of birth: {DATE_OF_BIRTH}\nEmail: {EMAIL}"),
    T("payroll_05", "chat", False,
      "{FIRST_NAME}: sending my details now\n{FIRST_NAME}: {AU_TFN}\n"
      "{FIRST_NAME}: {AU_BSB} {AU_BANK_ACCOUNT}\n{FIRST_NAME#2}: got them, thanks"),
    T("tax_03", "letter", True,
      "{PERSON}\n{AU_ADDRESS:multi_line}\n\nRe: Tax return for {PERSON}, TFN {AU_TFN}, "
      "ABN {AU_ABN}\nPlease call us on {AU_PHONE:landline} if any details have changed."),
    T("tax_04", "email", True,
      "{EMAIL} wrote: can you lodge my return? Tax File No. {AU_TFN}, born {DATE_OF_BIRTH}. "
      "Cheers, {FIRST_NAME}"),
    T("tfn_05", "letter", True,
      "The TFN you quoted ({AU_TFN}) does not match the name {PERSON:surname_first} on our "
      "records. Please call {AU_PHONE:landline}."),
    T("tfn_06", "list", False,
      "{PERSON}\t{AU_TFN}\t{DATE_OF_BIRTH}\t{AU_ADDRESS}"),
    T("super_01", "onboarding_form", True,
      "Rollover request for member {PERSON} (DOB {DATE_OF_BIRTH})\nTax file number: {AU_TFN}\n"
      "Fund ABN: {AU_ABN}\nMember email: {EMAIL}"),

    # --- businesses, invoices and companies ---------------------------------
    T("invoice_05", "invoice", True,
      "QUOTE #{INVOICE_NO}\nFrom: {COMPANY} (A.B.N. {AU_ABN}; A.C.N. {AU_ACN})\n"
      "Prepared for {PERSON}\nContact: {EMAIL} | {AU_PHONE:mobile}\nValid until {DATE}"),
    T("invoice_06", "invoice", False,
      "{COMPANY}\n{AU_ACN} / {AU_ABN}\n{AU_ADDRESS}\nInvoice {INVOICE_NO} - {AMOUNT}"),
    T("invoice_07", "email", True,
      "Thanks for your business! Please transfer {AMOUNT} to {COMPANY}, BSB {AU_BSB}, "
      "acct {AU_BANK_ACCOUNT}, and quote invoice {INVOICE_NO}. Questions? Email {EMAIL}."),
    T("company_03", "company_extract", True,
      "Company search result\nOrganisation: {COMPANY}\nAustralian Company Number (ACN): {AU_ACN}\n"
      "Registered office: {AU_ADDRESS}\nSecretary: {PERSON}"),
    T("company_04", "email", True,
      "Hi {FIRST_NAME}, the new entity is set up. ACN is {AU_ACN} and the ABN should come "
      "through next week. The director paperwork is under your name, {PERSON}."),
    T("company_05", "chat", True,
      "is {AU_ACN} the right company number for {COMPANY}? the form keeps rejecting it"),
    T("supplier_02", "onboarding_form", True,
      "Vendor details\nTrading name: {COMPANY}\nABN: {AU_ABN}\nACN (if applicable): {AU_ACN}\n"
      "Remittance email: {EMAIL}\nBank: {AU_BSB} / {AU_BANK_ACCOUNT}"),
    T("contract_01", "letter", True,
      "This agreement is made on {DATE} between {COMPANY} (ACN {AU_ACN}) of {AU_ADDRESS} "
      "and {PERSON} of {AU_ADDRESS#2}."),
    T("abn_01", "chat", True,
      "can someone check ABN {AU_ABN} for me? supplier is {COMPANY}, contact {PERSON} on {AU_PHONE}"),
    T("abn_02", "invoice", False,
      "{PERSON} - Freelance design\n{AU_ABN}\n{EMAIL}\nInvoice {INVOICE_NO} | {AMOUNT} | due {DATE}"),
    T("abn_03", "chat", True,
      "Q: do I need to put my ABN on the invoice? mine is {AU_ABN}\n"
      "A: yes, and your name - so {PERSON}, {AU_ABN}"),
    T("acn_02", "letter", False,
      "{COMPANY} | {AU_ACN} | {AU_ADDRESS:comma} | {AU_PHONE:landline}"),
    T("acn_03", "letter", True,
      "We act for {COMPANY} (Australian Company Number {AU_ACN}) in relation to the debt "
      "owed by {PERSON}."),

    # --- health ---------------------------------------------------------------
    T("medicare_05", "health_form", True,
      "Patient: {PERSON:surname_first}\nD.O.B.: {DATE_OF_BIRTH}\nMedicare card no.: "
      "{AU_MEDICARE:irn}\nNext of kin: {PERSON#2}, {AU_PHONE#2}"),
    T("medicare_06", "sms", False,
      "Hi {FIRST_NAME}, we have {AU_MEDICARE} on file for you - reply YES if this is still correct."),
    T("medicare_07", "email", True,
      "Dear Dr {PERSON#2},\n\nReferral for {PERSON} (DOB {DATE_OF_BIRTH}), Medicare {AU_MEDICARE}. "
      "Patient mobile {AU_PHONE:mobile}, email {EMAIL}.\n\nKind regards,\n{PERSON#3}"),
    T("medicare_08", "chat", True,
      "my medicare number changed to {AU_MEDICARE:irn} after the new card came, can you update "
      "it? dob {DATE_OF_BIRTH}"),
    T("pharmacy_01", "health_form", True,
      "Script for {PERSON}\nAddress: {AU_ADDRESS}\nMedicare: {AU_MEDICARE}\n"
      "Prescriber: Dr {PERSON#2}\nDate dispensed: {DATE}"),
    T("insurance_01", "list", False,
      "Member: {PERSON}\n{AU_MEDICARE}\n{DATE_OF_BIRTH}\n{AU_ADDRESS:comma}\n{EMAIL}"),
    T("school_01", "onboarding_form", True,
      "Student: {PERSON}\nDate of birth: {DATE_OF_BIRTH}\nParent/guardian: {PERSON#2}\n"
      "Guardian mobile: {AU_PHONE#2}\nMedicare number: {AU_MEDICARE}"),
    T("gov_01", "letter", True,
      "Your Medicare and tax details: Medicare {AU_MEDICARE:irn}, TFN {AU_TFN}.\n"
      "Customer: {PERSON}\n{AU_ADDRESS:multi_line}"),

    # --- identity documents ------------------------------------------------
    T("licence_01", "id_check", True,
      "DRIVER LICENCE DETAILS\nState of issue: NSW\nLicence number: {AU_DRIVER_LICENCE:NSW}\n"
      "Name on licence: {PERSON}\nDate of birth: {DATE_OF_BIRTH}"),
    T("licence_02", "email", True,
      "Hi, attached is my licence. The number is {AU_DRIVER_LICENCE:VIC} (VIC) in case the "
      "photo is blurry. Thanks, {PERSON}"),
    T("licence_03", "chat", True,
      "{FIRST_NAME}: rego form wants my DL# - it's {AU_DRIVER_LICENCE:QLD}"),
    T("licence_04", "booking", True,
      "Vehicle hire agreement {REF_NO}\nHirer: {PERSON}\nDriver's licence: "
      "{AU_DRIVER_LICENCE:SA} (SA)\nMobile: {AU_PHONE:mobile}\nPick-up: {DATE}"),
    T("licence_05", "letter", True,
      "Parking notice {REF_NO}\nRegistered operator: {PERSON}\nLicence no {AU_DRIVER_LICENCE:WA}\n"
      "{AU_ADDRESS:multi_line}"),
    T("licence_06", "list", False,
      "{PERSON:surname_first} | {DATE_OF_BIRTH} | {AU_DRIVER_LICENCE:TAS} | {AU_PHONE}"),
    T("licence_07", "id_check", True,
      "Proof of identity: ACT driver licence {AU_DRIVER_LICENCE:ACT}, expiring {DATE}. "
      "Holder {PERSON}, {AU_ADDRESS}."),
    T("passport_02", "email", True,
      "Hi {FIRST_NAME},\n\nYour flight is booked. Passport number on the booking: {AU_PASSPORT}. "
      "If that's wrong reply to this email or call {AU_PHONE:landline}."),
    T("passport_03", "onboarding_form", True,
      "APPLICANT\nFamily name / Given names: {PERSON:surname_first}\nDate of birth: "
      "{DATE_OF_BIRTH}\nAustralian passport no.: {AU_PASSPORT}\nEmail address: {EMAIL}"),
    T("passport_04", "chat", False,
      "ok heres mine {AU_PASSPORT} exp {DATE}"),
    T("passport_05", "booking", True,
      "Guest registration\nName: {PERSON}\nPassport: {AU_PASSPORT}\n"
      "Home address: {AU_ADDRESS:comma}\nPhone: {AU_PHONE}"),
    T("identity_02", "id_check", True,
      "100-point check for {PERSON}: passport {AU_PASSPORT} (70 pts), Medicare card "
      "{AU_MEDICARE} (25 pts), {AU_DRIVER_LICENCE:NSW} NSW licence (40 pts)."),
    T("identity_03", "email", True,
      "To verify your identity we matched your driver licence {AU_DRIVER_LICENCE:VIC} and date "
      "of birth {DATE_OF_BIRTH}. Account holder: {PERSON:surname_first}. Ref {REF_NO}."),
    T("identity_04", "id_check", False,
      "ID sighted - {PERSON}, {AU_DRIVER_LICENCE:NT}, {AU_PASSPORT}"),

    # --- banking ------------------------------------------------------------
    T("bank_04", "statement", True,
      "Account name: {PERSON}\nBSB: {AU_BSB}   Account number: {AU_BANK_ACCOUNT}\n"
      "Statement period ending {DATE}\nClosing balance {AMOUNT}"),
    T("bank_05", "onboarding_form", True,
      "Direct debit request\nAccount holder: {PERSON:surname_first}\nBranch (BSB): {AU_BSB}\n"
      "Account no: {AU_BANK_ACCOUNT}\nCustomer number {CUSTOMER_NO}\nPhone {AU_PHONE:mobile}"),
    T("bank_06", "sms", False,
      "{AU_BSB} {AU_BANK_ACCOUNT} - {PERSON} - {AMOUNT} for the bond"),
    T("bank_07", "email", True,
      "From: {EMAIL}\nTo: Accounts team\n\nPlease refund {AMOUNT} to {AU_BSB}, "
      "{AU_BANK_ACCOUNT}. Order {ORDER_ID}.\n{FIRST_NAME}"),
    T("gym_01", "email", True,
      "Welcome {FIRST_NAME}! Membership {CUSTOMER_NO} is active. We'll direct debit {AMOUNT} "
      "fortnightly from {AU_BSB} {AU_BANK_ACCOUNT}. Emergency contact on file: {PERSON#2}, "
      "{AU_PHONE#2}."),
    T("car_01", "sms", False,
      "Selling my car, call or text {AU_PHONE:mobile}. Inspection at {AU_ADDRESS}. Cash or "
      "transfer to {AU_BSB} {AU_BANK_ACCOUNT}."),

    # --- rental -------------------------------------------------------------
    T("rental_05", "rental_application", True,
      "Tenancy application\nApplicant 1: {PERSON}\nCurrent address: {AU_ADDRESS:multi_line}\n"
      "Phone: {AU_PHONE:mobile}\nEmail: {EMAIL}\nID: passport {AU_PASSPORT}"),
    T("rental_06", "email", True,
      "Hi, I'm the previous landlord for {PERSON}, who rented {AU_ADDRESS} with us. Happy to "
      "chat - {AU_PHONE} or {EMAIL}. - {PERSON#2}"),
    T("rental_07", "rental_application", True,
      "Bond lodgement {REF_NO}\nTenant: {PERSON}, DOB {DATE_OF_BIRTH}\nRental premises: "
      "{AU_ADDRESS}\nRefund to BSB {AU_BSB} acc {AU_BANK_ACCOUNT}"),

    # --- customer support ------------------------------------------------------
    T("support_05", "chat", True,
      "Customer: hi, can you send the receipt to {EMAIL} instead? my phone {AU_PHONE:mobile} "
      "is broken\nAgent: Sure, done."),
    T("support_06", "ticket", True,
      "Ticket {REF_NO} - caller {PERSON} ({AU_PHONE}) wants their email changed from "
      "{EMAIL} to {EMAIL#2}."),
    T("support_07", "chat", True,
      "Agent: for security, what's your date of birth and postcode?\n"
      "Customer: {DATE_OF_BIRTH}, and I live at {AU_ADDRESS}"),
    T("support_08", "sms", False,
      "{PERSON} {AU_PHONE:mobile} {EMAIL}"),
    T("support_09", "email", True,
      "To whom it may concern,\n\nMy name is {PERSON} and my customer number is {CUSTOMER_NO}. "
      "I was charged twice on {DATE}. Please contact me at {EMAIL} or {AU_PHONE:landline}.\n\n"
      "{FIRST_NAME}"),
    T("delivery_01", "label", False,
      "Deliver to: {PERSON}\n{AU_ADDRESS:multi_line}\nPh {AU_PHONE:mobile}\nConsignment {TRACKING}"),

    # --- employment ---------------------------------------------------------
    T("hr_01", "onboarding_form", True,
      "Onboarding checklist - {PERSON}\n[x] TFN declaration ({AU_TFN})\n[x] Super choice form\n"
      "[x] Bank details {AU_BSB} / {AU_BANK_ACCOUNT}\n[ ] Copy of passport {AU_PASSPORT}"),
    T("hr_02", "onboarding_form", True,
      "Employee: {PERSON}\nEmergency contact: {PERSON#2}\nRelationship: partner\n"
      "Contact number: {AU_PHONE#2}\nEmail: {EMAIL#2}"),
    T("cv_02", "resume", True,
      "{PERSON:surname_first}\nEmail: {EMAIL}  |  Mobile: {AU_PHONE:mobile}\n"
      "Location: {AU_ADDRESS}\n\nEXPERIENCE\nWorked at {COMPANY}"),
    T("cv_03", "letter", True,
      "Dear Hiring Manager,\n\nI am writing to apply for the role at {COMPANY}. You can reach "
      "me on {AU_PHONE} or at {EMAIL}.\n\nYours sincerely,\n{PERSON}"),

    # --- dates of birth without the word "DOB" --------------------------------
    T("dob_01", "sms", True,
      "Happy birthday {FIRST_NAME}! Our records show you were born on {DATE_OF_BIRTH} - enjoy "
      "a free coffee on us."),
    T("dob_02", "onboarding_form", True,
      "Birth date: {DATE_OF_BIRTH}\nGiven name: {FIRST_NAME}\nPhone: {AU_PHONE}"),

    # --- top-ups for the rarer labels (ACN, passport, licence, Medicare, ABN) ---
    T("acn_04", "chat", False,
      "{PERSON}: what's our company's number again?\n{PERSON#2}: {AU_ACN}, ABN is {AU_ABN}"),
    T("acn_05", "onboarding_form", True,
      "Business name registration\nHolder: {COMPANY}\nACN: {AU_ACN}\n"
      "Principal place of business: {AU_ADDRESS}\nContact email: {EMAIL}"),
    T("acn_06", "receipt", True,
      "Thank you for shopping with {COMPANY}. Company no. {AU_ACN} | ABN {AU_ABN} | "
      "{AU_PHONE:landline}"),
    T("acn_07", "letter", True,
      "Directors' resolution - {COMPANY} (A.C.N. {AU_ACN}). Present: {PERSON}, {PERSON#2}."),
    T("acn_08", "ticket", False,
      "re {AU_ACN} - {COMPANY} - annual review due {DATE}"),
    T("abn_04", "email", True,
      "Our Australian Business Number has changed to {AU_ABN}. Please update your records.\n"
      "{PERSON}, {COMPANY}"),
    T("abn_05", "list", False,
      "{COMPANY}, {AU_ABN}, {AU_ADDRESS:comma}"),
    T("passport_06", "booking", True,
      "Travel insurance policy {REF_NO}\nInsured: {PERSON}\nPassport number {AU_PASSPORT}\n"
      "Date of birth {DATE_OF_BIRTH}\nEmergency phone {AU_PHONE}"),
    T("passport_07", "chat", False,
      "booking for {PERSON}: {AU_PASSPORT}, {DATE_OF_BIRTH}"),
    T("passport_08", "booking", True,
      "Travel document no: {AU_PASSPORT} (Australia). Traveller: {PERSON:surname_first}, "
      "mobile {AU_PHONE:mobile}."),
    T("passport_09", "id_check", True,
      "ID provided: {AU_PASSPORT} (passport), {AU_MEDICARE} (Medicare)"),
    T("passport_10", "email", True,
      "Your passport application for {PERSON} has been received. Previous passport: "
      "{AU_PASSPORT}. We will email {EMAIL} when it ships."),
    T("licence_08", "list", False,
      "Customer {PERSON}, ph {AU_PHONE}, {AU_DRIVER_LICENCE:QLD} (QLD), {EMAIL}"),
    T("licence_09", "email", True,
      "Can you resend your drivers licence number? We have {AU_DRIVER_LICENCE:NSW} but it "
      "doesn't match the name {PERSON}."),
    T("licence_10", "onboarding_form", True,
      "Driver licence no. {AU_DRIVER_LICENCE:TAS}\nLicence class: C\nFull name: {PERSON}\n"
      "Address: {AU_ADDRESS}"),
    T("licence_11", "chat", True,
      "rental counter needs a licence - mine is {AU_DRIVER_LICENCE:VIC}. {FIRST_NAME}"),
    T("medicare_09", "list", False,
      "{PERSON:surname_first}, {AU_MEDICARE}, {AU_PHONE:mobile}"),
    T("medicare_10", "sms", True,
      "Medicare # {AU_MEDICARE:irn} confirmed for {PERSON}, appointment {DATE} {TIME}."),
    T("medicare_11", "email", True,
      "Your Medicare number {AU_MEDICARE} was used for a claim on {DATE}. If this wasn't you, "
      "call {AU_PHONE:landline}."),
)

EXTRA_NEGATIVE_TEMPLATES: tuple[Template, ...] = (
    T("neg_11", "notice", True,
      "Your driver licence renewal is due on {DATE}. Renew online to avoid a late fee."),
    T("neg_12", "notice", True,
      "Passport photos must be taken within the last 6 months. Bring two copies to your "
      "appointment on {DATE} at {TIME}."),
    T("neg_13", "notice", True,
      "ABN lookup is currently unavailable. Try again after {TIME}. Reference {REF_NO}."),
    T("neg_14", "notice", True,
      "Medicare rebates for item {CARD_LAST4} increased on {DATE}."),
    T("neg_15", "sms", True,
      "Please email the signed form to the office. Do not send your TFN, Medicare or bank "
      "details by SMS."),
    T("neg_16", "sms", False,
      "Order {ORDER_ID} total {AMOUNT}. Tracking {TRACKING}. Need help? Reply to this message."),
    T("neg_17", "notice", True,
      "BSB and account numbers must be entered without spaces. Customer number {CUSTOMER_NO}."),
    T("neg_18", "email", True,
      "Meeting notes {DATE}: discussed the new ACN registration process and payroll changes. "
      "Next review {DATE#2}."),
)

PII_TEMPLATES = PII_TEMPLATES + EXTRA_PII_TEMPLATES
NEGATIVE_TEMPLATES = NEGATIVE_TEMPLATES + EXTRA_NEGATIVE_TEMPLATES

ALL_TEMPLATES: tuple[Template, ...] = PII_TEMPLATES + NEGATIVE_TEMPLATES
