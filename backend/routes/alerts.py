"""
CyberSentry – Alerts Blueprint
"""

from datetime import datetime, timezone
from flask import Blueprint, request, jsonify
from models.db_models import db, Alert

alerts_bp = Blueprint('alerts', __name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@alerts_bp.route('/api/alerts', methods=['GET'])
def list_alerts():
    is_read = request.args.get('is_read')
    is_resolved = request.args.get('is_resolved')
    risk_level = request.args.get('risk_level')
    page = int(request.args.get('page', 1))
    per_page = min(int(request.args.get('per_page', 20)), 100)

    q = Alert.query

    if is_read is not None:
        q = q.filter(Alert.is_read == (is_read.lower() == 'true'))
    if is_resolved is not None:
        q = q.filter(Alert.is_resolved == (is_resolved.lower() == 'true'))
    if risk_level:
        q = q.filter(Alert.risk_level == risk_level)

    q = q.order_by(Alert.id.desc())
    pagination = q.paginate(page=page, per_page=per_page, error_out=False)

    return jsonify({
        'alerts': [a.to_dict() for a in pagination.items],
        'total': pagination.total,
        'page': page,
        'per_page': per_page,
        'pages': pagination.pages,
    })


@alerts_bp.route('/api/alerts/count', methods=['GET'])
def alert_count():
    unread = Alert.query.filter_by(is_read=False).count()
    unresolved = Alert.query.filter_by(is_resolved=False).count()
    total = Alert.query.count()
    return jsonify({'unread': unread, 'unresolved': unresolved, 'total': total})


@alerts_bp.route('/api/alerts/<int:alert_id>/read', methods=['PUT'])
def mark_read(alert_id):
    alert = Alert.query.get_or_404(alert_id)
    alert.is_read = True
    db.session.commit()
    return jsonify(alert.to_dict())


@alerts_bp.route('/api/alerts/<int:alert_id>/resolve', methods=['PUT'])
def mark_resolved(alert_id):
    alert = Alert.query.get_or_404(alert_id)
    alert.is_resolved = True
    alert.is_read = True
    db.session.commit()
    return jsonify(alert.to_dict())


@alerts_bp.route('/api/alerts/<int:alert_id>', methods=['DELETE'])
def delete_alert(alert_id):
    alert = Alert.query.get_or_404(alert_id)
    db.session.delete(alert)
    db.session.commit()
    return jsonify({'message': f'Alert {alert_id} deleted successfully'})
