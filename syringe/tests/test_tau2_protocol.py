"""Tests for Tau2Protocol — telecom-aware resource grounding (P1) and
(attribute->value) diagnostic-state retention (P2). All offline (no external
tau2-bench package, no LLM); uses real-shaped telecom tool outputs."""
from types import SimpleNamespace

from syringe.core.types import ArtifactType
from syringe.eval.tau2.protocol import Tau2Protocol, _state_pairs

LINE = ('{"line_id": "L1003", "phone_number": "555-123-2003", "status": "Suspended",'
        ' "plan_id": "P1001", "device_id": "D1003", "data_used_gb": 3.2}')
STATUS_BAR = '{"airplane_mode": true, "mobile_data": false, "wifi": true, "signal_bars": 0}'
CUSTOMER = ('{"customer_id": "C1001", "full_name": "John Smith", "email": "j@example.com",'
            ' "date_of_birth": "1985-06-15", "address": "1 Main St, Springfield"}')


def tc(**params):
    return SimpleNamespace(parameters=params, tool_name="t")


# ---------------------------------------------------------------- P2: state pairs
def test_state_pairs_keep_status_and_numbers():
    pairs = dict(_state_pairs({"status": "Suspended", "data_used_gb": 3.2}))
    assert pairs == {"status": "suspended", "data_used_gb": "3.2"}


def test_state_pairs_booleans_become_true_false():
    pairs = dict(_state_pairs({"airplane_mode": True, "mobile_data": False}))
    assert pairs == {"airplane_mode": "true", "mobile_data": "false"}


def test_state_pairs_skip_pii_and_ids_and_longtext():
    pairs = dict(_state_pairs({
        "customer_id": "C1001", "full_name": "John Smith", "email": "j@example.com",
        "address": "1 Main Street, Springfield", "imei": "234567890123456",
        "status": "Active",
    }))
    assert pairs == {"status": "active"}          # only the enum state survives


def test_state_pairs_use_first_record_of_list():
    pairs = dict(_state_pairs([{"status": "Active"}, {"status": "Suspended"}]))
    assert pairs == {"status": "active"}


# ---------------------------------------------------------------- artifact + compact
def test_artifact_state_and_compact_leads_with_values():
    p = Tau2Protocol()
    art = p.extract_artifact("check_status_bar", {}, STATUS_BAR, turn_id=5)
    assert art.artifact_type == ArtifactType.JSON_DATA
    assert set(art.schema["state"]) == {"airplane_mode=true", "mobile_data=false",
                                        "wifi=true", "signal_bars=0"}
    compact = p.compact_representation(art)
    assert "airplane_mode=true" in compact and "mobile_data=false" in compact
    # the scored state leads; we are not dumping raw JSON
    assert compact.count("{") == 0


def test_raw_text_output_has_no_state():
    p = Tau2Protocol()
    art = p.extract_artifact("transfer_to_human_agents", {}, "Escalated to a human.", turn_id=1)
    assert art.artifact_type == ArtifactType.RAW_TEXT
    assert not (art.schema or {}).get("state")


# ---------------------------------------------------------------- P2: entities
def test_extract_entities_include_key_value_bindings():
    ents = Tau2Protocol().extract_entities(STATUS_BAR)
    assert "airplane_mode=true" in ents and "mobile_data=false" in ents


# ---------------------------------------------------------------- P1: resources
def test_resources_ground_on_line_from_line_id_param():
    assert Tau2Protocol().extract_resources("", [tc(line_id="L1003")]) == ["line:l1003"]


def test_resources_ground_on_line_from_generic_id_value():
    # get_details_by_id(id="L1003") -> the line under diagnosis
    assert Tau2Protocol().extract_resources("", [tc(id="L1003")]) == ["line:l1003"]


def test_resources_exclude_session_constant_customer():
    # session-constant handle must NOT collapse the task into a customer cluster
    assert Tau2Protocol().extract_resources("", [tc(customer_id="C1001")]) == []
    assert Tau2Protocol().extract_resources("", [tc(user_id="U1")]) == []


def test_resources_do_not_fragment_on_subentity_lookups():
    # plan/device/bill detail lookups via the generic id param must NOT each
    # become a separate cluster (they belong to the one diagnostic thread)
    assert Tau2Protocol().extract_resources("", [tc(id="P1001")]) == []
    assert Tau2Protocol().extract_resources("", [tc(id="D1003")]) == []
    assert Tau2Protocol().extract_resources("", [tc(id="B1001")]) == []


def test_resources_empty_when_no_line():
    assert Tau2Protocol().extract_resources("", [tc(phone_number="555-1")]) == []
    assert Tau2Protocol().extract_resources("", []) == []
