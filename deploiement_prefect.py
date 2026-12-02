from datetime import timedelta

from prefect import serve

from pipeline_prefect import all_pipeline, train


if __name__ == "__main__":
    all_deployment = all_pipeline.to_deployment(
        name="ml-pipeline-all",
        interval=timedelta(days=1),
    )

    train_deployment = train.to_deployment(
        name="ml-pipeline-train",
        interval=timedelta(days=1),
    )

    serve(all_deployment, train_deployment)
