from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_all,
    flow_clean,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_model,
    flow_predict,
    flow_prepare,
    flow_test,
    flow_train,
)

if __name__ == "__main__":
    serve(
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
            tags=["mlops", "full-pipeline"],
        ),
        flow_install.to_deployment(name="ml-pipeline-install"),
        flow_prepare.to_deployment(name="ml-pipeline-prepare"),
        flow_train.to_deployment(name="ml-pipeline-train"),
        flow_evaluate.to_deployment(name="ml-pipeline-evaluate"),
        flow_predict.to_deployment(name="ml-pipeline-predict"),
        flow_test.to_deployment(name="ml-pipeline-test"),
        flow_clean.to_deployment(name="ml-pipeline-clean"),
        flow_code.to_deployment(name="ml-pipeline-code"),
        flow_model.to_deployment(name="ml-pipeline-model"),
    )
