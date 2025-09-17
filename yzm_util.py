import logging
import os
import sys
import time

import requests
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from train import cnn_graph
from process import vec2text, convert2gray
from getimg import CAPTCHA_HEIGHT, CAPTCHA_WIDTH, CAPTCHA_LEN, CAPTCHA_LIST, load_image
import numpy as np

# 把会话创建放在外面，延长其生命周期
sess = tf.Session()
x = tf.placeholder(tf.float32, [None, CAPTCHA_HEIGHT * CAPTCHA_WIDTH])
keep_prob = tf.placeholder(tf.float32)
y_conv = cnn_graph(x, keep_prob, (CAPTCHA_HEIGHT, CAPTCHA_WIDTH))
saver = tf.train.Saver()
path = os.path.dirname(sys.argv[0])
saver.restore(sess, tf.train.latest_checkpoint(path))
predict = tf.argmax(tf.reshape(y_conv, [-1, CAPTCHA_LEN, len(CAPTCHA_LIST)]), 2)

# 验证码图片转化为文本
def captcha2text(image_list):
    vector_list = sess.run(predict, feed_dict={x: image_list, keep_prob: 1})
    vector_list = vector_list.tolist()
    text_list = [vec2text(vector) for vector in vector_list]
    return text_list

def captcha2text_util(filename):
    image_a = load_image(filename)
    img_array = np.array(image_a)
    image = convert2gray(img_array)
    image = image.flatten() / 255
    pre_text = captcha2text([image])
    print("识别出来的：", pre_text)
    return pre_text

if __name__ == '__main__':
    file_path = ""
    for i in range(1000):
        print(f"Starting iteration {i}")
        try:
            url = 'https://loccitane.vipsale.cn/BaseService.axd?action=GetVerifyCode'
            current_time = int(time.time() * 1000)
            full_url = f"{url}&t={current_time}"
            response = requests.get(full_url)
            file_path = os.path.join('yzmUnconfirm', f'verify_code_{current_time}_.png')
            with open(file_path, 'wb') as f:
                f.write(response.content)

            pre_text = captcha2text_util(file_path)
            if pre_text[0]:
                new_file_path = os.path.join('yzmUnconfirm', pre_text[0] + "." + file_path.split(".")[1])
                if os.path.exists(new_file_path):
                    continue
                os.rename(file_path, new_file_path)
            # 不再需要在循环内重置默认计算图，因为会话生命周期延长了
        except FileExistsError as e:
            logging.error(e)
        except Exception as e:
            logging.error(f"file_path:{file_path} e:{str(e)}")
            break
        print(f"Ending iteration {i}")
    # 最后记得关闭会话，释放资源
    sess.close()

# if __name__ == '__main__':
#     captcha2text_util("yzm/9987.png")