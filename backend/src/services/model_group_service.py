"""
InspectAI Model Group Service
-----------------------------
Business logic for Model Groups organization.
Handles group creation, listing with aggregated non-deleted model counts,
updating, group member retrieval, and safe group deletion (unassigning member models).
"""

from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from bson import ObjectId
from fastapi import HTTPException
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from db.schemas import ModelGroupSchema
from api.deps import build_tenant_filter, tenant_fields


def validate_group_name(
    db: Database,
    name: str,
    current_group_id: Optional[str] = None,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> str:
    """
    Validates group name presence, whitespace, maximum length (100 chars),
    and case-insensitive uniqueness against existing model_groups within the tenant scope.
    """
    if not name or not name.strip():
        raise HTTPException(status_code=400, detail="Group name is required and cannot be empty or whitespace-only.")

    trimmed = name.strip()
    if len(trimmed) > 100:
        raise HTTPException(status_code=400, detail="Group name cannot exceed 100 characters.")

    # Case-insensitive duplicate check among group documents in ad_models within tenant scope
    regex_pattern = f"^{regex_escape(trimmed)}$"
    tenant_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)
    query: Dict[str, Any] = {**tenant_clause, "is_group": True, "name": {"$regex": regex_pattern, "$options": "i"}}
    if current_group_id and ObjectId.is_valid(current_group_id):
        query["_id"] = {"$ne": ObjectId(current_group_id)}

    existing = db.ad_models.find_one(query)
    if existing:
        raise HTTPException(status_code=400, detail=f"A model group with the name '{trimmed}' already exists.")

    return trimmed


def regex_escape(text: str) -> str:
    """Escapes special regex characters for safe MongoDB regex matching."""
    import re
    return re.escape(text)


def create_model_group(
    db: Database,
    name: str,
    description: Optional[str] = None,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a new model group scoped to company_id + workspace_id + user_id."""
    trimmed_name = validate_group_name(db, name, user_id=user_id, company_id=company_id, workspace_id=workspace_id)

    doc = ModelGroupSchema(
        name=trimmed_name,
        description=description.strip() if description and description.strip() else None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc)
    )

    data = doc.model_dump()
    data["is_group"] = True
    data.update(tenant_fields(user_id=user_id, company_id=company_id, workspace_id=workspace_id))

    try:
        res = db.ad_models.insert_one(data)
    except DuplicateKeyError:
        raise HTTPException(status_code=400, detail=f"A model group with the name '{trimmed_name}' already exists.")

    data["_id"] = str(res.inserted_id)
    data["id"] = str(res.inserted_id)
    data["model_count"] = 0
    return data


def get_model_groups(
    db: Database,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Returns all model groups sorted by name ASC for active tenant scope, with aggregated model_count
    excluding deleted models (status == 'deleted').
    """
    user_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)

    # 1. Single aggregation query for model counts by group_id (excludes status=='deleted' and is_group==True)
    pipeline = [
        {"$match": {**user_clause, "status": {"$ne": "deleted"}, "group_id": {"$ne": None}, "is_group": {"$ne": True}}},
        {"$group": {"_id": "$group_id", "count": {"$sum": 1}}}
    ]
    counts_cursor = db.ad_models.aggregate(pipeline)
    count_map = {str(item["_id"]): item["count"] for item in counts_cursor if item.get("_id")}

    # 2. Query groups
    group_query = {**user_clause, "is_group": True}
    cursor = db.ad_models.find(group_query).sort("name", 1)
    groups = []
    for doc in cursor:
        g_id = str(doc["_id"])
        doc["id"] = g_id
        doc["_id"] = g_id
        doc["model_count"] = count_map.get(g_id, 0)
        groups.append(doc)
    return groups


def get_model_group(
    db: Database,
    group_id: str,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Returns details for a single group including member models list."""
    if not group_id or not ObjectId.is_valid(group_id):
        raise HTTPException(status_code=400, detail=f"Invalid group_id format '{group_id}'.")

    user_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)

    group_query = {**user_clause, "_id": ObjectId(group_id), "is_group": True}
    doc = db.ad_models.find_one(group_query)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Model group with ID '{group_id}' not found.")

    g_id = str(doc["_id"])
    doc["id"] = g_id
    doc["_id"] = g_id

    # Fetch member models (excluding deleted and groups)
    member_query = {
        **user_clause,
        "group_id": ObjectId(group_id),
        "status": {"$ne": "deleted"},
        "is_group": {"$ne": True}
    }
    models_cursor = db.ad_models.find(member_query).sort("name", 1)
    member_models = []
    for m in models_cursor:
        m["id"] = str(m["_id"])
        m["_id"] = str(m["_id"])
        if m.get("active_version_id"):
            m["active_version_id"] = str(m["active_version_id"])
        if m.get("group_id"):
            m["group_id"] = str(m["group_id"])
        member_models.append(m)

    doc["model_count"] = len(member_models)
    doc["models"] = member_models
    return doc


def update_model_group(
    db: Database,
    group_id: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Updates an existing model group's name and/or description."""
    if not group_id or not ObjectId.is_valid(group_id):
        raise HTTPException(status_code=400, detail=f"Invalid group_id format '{group_id}'.")

    user_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)

    group = db.ad_models.find_one({**user_clause, "_id": ObjectId(group_id), "is_group": True})
    if not group:
        raise HTTPException(status_code=404, detail=f"Model group with ID '{group_id}' not found.")

    updates: Dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}

    if name is not None:
        trimmed_name = validate_group_name(
            db,
            name,
            current_group_id=group_id,
            user_id=user_id,
            company_id=company_id,
            workspace_id=workspace_id,
        )
        updates["name"] = trimmed_name

    if description is not None:
        updates["description"] = description.strip() if description and description.strip() else None

    try:
        db.ad_models.update_one({**user_clause, "_id": ObjectId(group_id), "is_group": True}, {"$set": updates})
    except DuplicateKeyError:
        raise HTTPException(status_code=400, detail="A model group with that name already exists.")

    return get_model_group(db, group_id, user_id=user_id, company_id=company_id, workspace_id=workspace_id)


def delete_model_group(
    db: Database,
    group_id: str,
    user_id: Optional[str] = None,
    company_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Deletes a model group.
    CRITICAL: Unassigns all member models by setting group_id = None.
    NEVER deletes models, model versions, or historical inspections.
    """
    if not group_id or not ObjectId.is_valid(group_id):
        raise HTTPException(status_code=400, detail=f"Invalid group_id format '{group_id}'.")

    user_clause = build_tenant_filter(user_id=user_id, company_id=company_id, workspace_id=workspace_id)

    group = db.ad_models.find_one({**user_clause, "_id": ObjectId(group_id), "is_group": True})
    if not group:
        raise HTTPException(status_code=404, detail=f"Model group with ID '{group_id}' not found.")

    # 1. Unassign all models belonging to this group within tenant scope
    db.ad_models.update_many(
        {**user_clause, "group_id": ObjectId(group_id), "is_group": {"$ne": True}},
        {"$set": {"group_id": None, "updated_at": datetime.now(timezone.utc)}}
    )

    # 2. Delete group document
    db.ad_models.delete_one({**user_clause, "_id": ObjectId(group_id), "is_group": True})

    return {
        "message": f"Model group '{group.get('name')}' deleted successfully. Associated models have been ungrouped.",
        "group_id": group_id
    }


