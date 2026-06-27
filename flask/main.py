#import all libraries
from flask import Flask,render_template,request
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2,requests
import imageio,json
import pytesseract
import easyocr
import os
import re, requests

  
vehicle_info=0
import tensorflow as tf
MODEL = tf.keras.models.load_model(r"..\model\hsrp.keras")
print(MODEL.summary())

app=Flask("__name__")
# declaration 
path="static/files/"
temp_filename = 'static/temp_file.jpg'
file="temp_file.jpg"

CLASS_NAMES = ['hsrp', 'normal']
html_page="image.html"

# declaration for image
data,f,file_name,image,predicted_class,confidence,frame_number=0,0,0,0,0,0,0
image_ext=['png','jpg',"jpeg"] # valid extension for image


def convert_to_ela_image(img, quality): #convert to image to ela image (return ela image)
    global file
    file="static/files/temp_file.jpg"
    temp_image = Image.open(img)
    return temp_image

def convert_to_ela_frames(img, quality): #convert to video frames to ela image (return ela frames of video)
    path=img
    temp_image = Image.open(img)
    return img



def extract_license_plate_text(image_path):
    # Define the paths to the downloaded models
    # detection_model_path = 'path/to/det_chinese_lite_v3.1.pth'
    # recognition_model_path = 'path/to/recognition_v1.1.pth'

    reader = easyocr.Reader(['en'])
    image = cv2.imread(image_path)

    # Your image processing code here (if any)

    img_res = reader.readtext(image)

    if img_res:
        if predicted_class=='hsrp':
            plate_text = img_res[1][1]
        else:
            plate_text = img_res[0][1]
        res = "".join(re.split("[^a-zA-Z0-9]*", plate_text)).upper()
        print(res)
        
    digit2=res[-4:]
    to_remove_chars = {"O": "0", "I": "1", "G":"6", "T":"1","S": "6", "Z": "7","A":"4","L":"4"}
    for char in to_remove_chars.keys():
        digit2 = digit2.replace(char, to_remove_chars[char])


    st1=res[:2]
    to_remove_chars = {"1": "I", "5": "S", "6":"G", "7": "Z", "0": "O","4":"A","I":"T"}
    for char in to_remove_chars.keys():
        st1 = st1.replace(char, to_remove_chars[char])


    digit1=res[2:4]
    to_remove_chars = {"I": "1","G":"6", "S": "5", "Z": "7", "O": "0","A":"4","L":"4"}
    for char in to_remove_chars.keys():
         digit1 = digit1.replace(char, to_remove_chars[char])


    st2=res[4:6]
    to_remove_chars = {"1": "I", "6":"G", "5": "S", "7": "Z", "0": "O","4":"A","3":"Z"}
    for char in to_remove_chars.keys():
        st2 = st2.replace(char, to_remove_chars[char])

    vehicle_reg_no=st1+digit1+st2+digit2

    return vehicle_reg_no

# Index page (common for all)   
@app.route("/")
def index(): 
    return render_template("index.html")

@app.route('/vehicle_info')
def vehical_info():
    # Example usage
    image_path = path+file_name
    license_plate_text = extract_license_plate_text(image_path)


    url = "https://rto-vehicle-information-verification-india.p.rapidapi.com/api/v1/rc/vehicleinfo"

    payload = {
        "reg_no": license_plate_text,
        "consent": "Y",
        "consent_text": "I hear by declare my consent agreement for fetching my information via AITAN Labs API"
    }
    headers = {
        "content-type": "application/json",
        "X-RapidAPI-Key": "05da3bc9afmsh6d28b3a6596edd1p1f23cejsn1975127d88b3",
        "X-RapidAPI-Host": "rto-vehicle-information-verification-india.p.rapidapi.com"
    }

    vehicle_info = requests.post(url, json=payload, headers=headers)

    print(vehicle_info.json())

    # Check if the request was successful (status code 200)
    if vehicle_info.status_code == 200:
        # Parse the JSON response
        data = vehicle_info.json()

        # Save the response into a JSON file
        with open('vehicle_info.json', 'w') as json_file:
            json.dump(data, json_file, indent=2)
            
        print("Response saved to vehicle_info.json")
    else:
        print(f"Error: {vehicle_info.status_code}, {vehicle_info.text}")

    jsonfile = 'vehicle_info.json'

    # Read JSON file
    with open(jsonfile, 'r') as file:
        data123 = json.load(file)

    # Extract specific information
    vehicle_info = {
        "Registration Number": data123["result"]["reg_no"],
        "Owner Name": data123["result"]["owner_name"],
        "Chassis Number": data123["result"]["chassis_no"],
        "Manufacturer": data123["result"]["vehicle_manufacturer_name"],
        "Model": data123["result"]["model"],
        "Fuel Type": data123["result"]["fuel_descr"],
        "Manufacturing Year": data123["result"]["manufacturing_yr"],
        "Color": data123["result"]["color"],
        "Insurance Company": data123["result"]["vehicle_insurance_details"]["insurance_company_name"],
        "Insurance Policy Number": data123["result"]["vehicle_insurance_details"]["policy_no"],
        "Insurance Valid Until": data123["result"]["vehicle_insurance_details"]["insurance_upto"],
    }
    print(vehical_info)
    return render_template(html_page,result=predicted_class,confidence=confidence,filename=path+file_name,filename1=file,vehicalinfo=vehicle_info)

# Result Page (common for all)   
@app.route("/Result")           
def Result(): 
    return render_template(html_page,redirect='/vehicle_info',result=predicted_class,confidence=confidence,filename=path+file_name,filename1=file)

 # Prediction Page (common for all)          
@app.route("/Predicting_Results")           
def Predicting_Results():
    global predicted_class,confidence ,file 
    predictions = MODEL.predict(data)  
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = round(np.max(predictions[0])*100,2)
    return render_template(html_page,redirect="/Result",result=predicted_class,confidence=confidence,filename=path+file_name,filename1=file)



# Image converting to ELA page
@app.route("/Image_ELA_Converting")
def Image_ELA_Converting():
    global data,image,temp_filename
    image=convert_to_ela_image(temp_filename,100)
    img_batch = np.expand_dims(image, 0)
    data=img_batch
    return render_template(html_page,redirect="/Predicting_Results",filename=path+file_name,filename1=file)

# Image resizing uploaded image
@app.route("/Image_resizing")
def Image_resizing():
    global image,temp_filename
    
    image=Image.open(path+file_name).resize((224,224))
    image.save(temp_filename, quality = 100)
    return render_template(html_page,redirect="/Image_ELA_Converting",filename=path+file_name)

# upoaded file is analysis formate and redirect to specific page
@app.route('/upload', methods = ['POST'])  
def upload():  
    global f,file_name,name1,html_page,msg_file,ext
    file_name=None
    
    if request.method == 'POST':  
        name1=["progtrckr-todo","progtrckr-todo","progtrckr-todo","progtrckr-todo","progtrckr-todo"]
        f = request.files['file']
        f.save(path+f.filename) 
        file_name=f.filename 
        ext=f.filename.split(".")[-1]
        if ext.lower() in image_ext:
            html_page="image.html"
            return render_template(html_page,redirect="/Image_resizing")
        else:
            error_msg="Invalid File Extension"
            return render_template("index.html",error_msg=error_msg)
    else:
        error_msg="Please Upload file"
        return render_template("index.html",error_msg=error_msg)

if __name__=="__main__":
    app.run(debug=True)