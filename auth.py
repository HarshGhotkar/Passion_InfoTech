"""
auth.py
=======
Lightweight Role-Based Access Control (RBAC), Password Hashing, and Edge API-Key
Authentication for VIT-IND-03 (FF_180 Security Compliance).
"""

import os
from functools import wraps
from flask import request, jsonify, session
from werkzeug.security import generate_password_hash, check_password_hash

EDGE_API_KEY = os.environ.get("EDGE_API_KEY", "vit-ind-03-edge-key")

# Pre-hashed demo industrial user directory (PBKDF2-SHA256)
USERS_DB = {
    "plant_manager": {
        "username": "plant_manager",
        "full_name": "Premanand Ghadekar",
        "role": "manager",
        "password_hash": generate_password_hash(os.environ.get("MANAGER_PASS", "Manager@2026")),
    },
    "tech_yogen": {
        "username": "tech_yogen",
        "full_name": "Yogen Gharge",
        "role": "technician",
        "password_hash": generate_password_hash(os.environ.get("TECH_PASS", "Tech@2026")),
    },
    "operator_view": {
        "username": "operator_view",
        "full_name": "Floor Operator",
        "role": "operator",
        "password_hash": generate_password_hash(os.environ.get("OP_PASS", "Operator@2026")),
    },
}


def authenticate_user(username, password):
    rec = USERS_DB.get((username or "").strip())
    if not rec:
        return None
    if check_password_hash(rec["password_hash"], password or ""):
        return {
            "username": rec["username"],
            "full_name": rec["full_name"],
            "role": rec["role"],
        }
    return None


def get_current_actor():
    """Returns current authenticated session user or Edge API-Key actor."""
    api_key = request.headers.get("X-API-Key", "")
    if api_key and api_key == EDGE_API_KEY:
        return {"username": "edge_sensor_node", "full_name": "Edge Sensor Bridge", "role": "edge"}
    user = session.get("user")
    if isinstance(user, dict) and "role" in user:
        return user
    return None


def require_roles(*allowed_roles):
    """Decorator enforcing authentication (401) and RBAC role check (403)."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            actor = get_current_actor()
            if not actor:
                return jsonify({
                    "error": "Authentication required. Please sign in as Technician/Manager or supply valid X-API-Key.",
                    "code": "AUTH_REQUIRED",
                }), 401
            if allowed_roles and actor.get("role") not in allowed_roles:
                return jsonify({
                    "error": f"Forbidden: role '{actor.get('role')}' lacks permission ({', '.join(allowed_roles)} required).",
                    "code": "FORBIDDEN_ROLE",
                }), 403
            return fn(*args, **kwargs)
        return wrapper
    return decorator
