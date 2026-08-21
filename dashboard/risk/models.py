import json

from django.db import models


class JsonAsDictField(models.JSONField):
    """JSONField that does not re-decode values already returned as dicts/lists."""

    def from_db_value(self, value, expression, connection):
        if value is None:
            return value
        if isinstance(value, (dict, list)):
            return value
        return json.loads(value, cls=self.decoder)


class CreditPrediction(models.Model):
    id = models.IntegerField(primary_key=True)
    created_at = models.DateTimeField()
    model_name = models.CharField(max_length=128)
    model_version = models.CharField(max_length=32)
    input_data = JsonAsDictField()
    probability = models.FloatField()
    risk_level = models.CharField(max_length=16)
    recommendation = models.CharField(max_length=16)
    explanation = JsonAsDictField(null=True, blank=True)

    class Meta:
        db_table = "predictions"
        managed = False
        ordering = ["-created_at"]
