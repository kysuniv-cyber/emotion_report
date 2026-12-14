from ultralytics import YOLO            # 모델을 다루는 클래스 이름

if __name__ == "__main__":
    model = YOLO("yolo11s-cls.pt")                # 분류 전용 pretrained 파일

    model.train(
        data="dataset",                      # dataset? dataset/train?
        epochs=10,                    # 첫 실행은 동작 확인용
        batch=16,                     # GPU 메모리 3GB
        imgsz=256,                     # 이번 실습 고정값
        device=0,                    # check_gpu.py가 알려준 값
        name="exp3",                      # 결과 폴더 이름
        seed=0,                      # 공정한 비교를 위한 고정값
    )