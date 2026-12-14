from ultralytics import YOLO            # 모델을 다루는 클래스 이름

if __name__ == "__main__":
    
    for exp in["exp1", "exp2", "exp3"]:
        
        model = YOLO(f"runs/classify/{exp}/weights/best.pt")                # 분류 전용 pretrained 파일

        metrics = model.val(
            data="dataset",                      # dataset? dataset/train?
            split="test",                      # test set으로 평가
            imgsz=256,                     # 이번 실습 고정값
            device=0,                    # check_gpu.py가 알려준 값
            name=f"{exp}_test",                      # 결과 폴더 이름
        )
        
        print(f"{exp} TEST Accuracy: {metrics.top1 * 100:.2f}%")