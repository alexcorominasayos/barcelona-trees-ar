using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Networking;

// One species as the API describes it. The field names must be exactly the same as in the JSON,
// because JsonUtility fills each field from the JSON key with the same name.
[System.Serializable]
public class SpeciesGuess
{
    public string species;
    public string common_name_es;
    public string common_name_ca;
    public int trees_in_barcelona;
    public float confidence;
}

// The whole answer of POST /process: the best species (the fields inherited from SpeciesGuess),
// plus whether the model is sure and the 3 most likely species.
[System.Serializable]
public class TreeAnswer : SpeciesGuess
{
    public bool sure;
    public SpeciesGuess[] top3;
}

// Press Space (or call Identify from a UI button): Unity captures the square inside the white
// viewfinder, sends it as a JPEG to the API and reads the answer. It follows Dolors' robot
// example, but it sends a photo in a form instead of a JSON.
public class TreeIdentifier : MonoBehaviour
{
    // Same computer as the API, so 127.0.0.1. A phone would need the PC's IP here.
    public string apiUrl = "http://127.0.0.1:5000/process";

    // Side of the viewfinder square, as a share of the screen height. Only what is inside it
    // is sent, so the model does not see the sky or the ground around the photo.
    [Range(0.2f, 1f)] public float viewfinderSize = 0.6f;

    // Save each capture as Captures/last_capture.jpg (next to Assets) to see what the model receives
    public bool saveLastCapture = true;

    private bool busy;   // true while waiting for an answer, so a second press does not send another photo

    private void Update()
    {
        Keyboard keyboard = Keyboard.current;
        // wasPressedThisFrame is true only in the frame the key goes down, not while it is held
        if (keyboard != null && keyboard.spaceKey.wasPressedThisFrame)
        {
            Identify();
        }
    }

    // Public so that a UI Button can call it from its OnClick list
    public void Identify()
    {
        if (!busy)
        {
            StartCoroutine(CaptureAndSend());
        }
    }

    private IEnumerator CaptureAndSend()
    {
        busy = true;

        // The screen can only be captured once the frame has been completely drawn
        yield return new WaitForEndOfFrame();
        Texture2D screenshot = ScreenCapture.CaptureScreenshotAsTexture();

        // Keep only the square inside the viewfinder, in the middle of the screen
        int side = Mathf.RoundToInt(screenshot.height * viewfinderSize);
        int x = (screenshot.width - side) / 2;
        int y = (screenshot.height - side) / 2;
        Texture2D square = new Texture2D(side, side, TextureFormat.RGB24, false);
        square.SetPixels(screenshot.GetPixels(x, y, side, side));
        square.Apply();

        byte[] jpg = square.EncodeToJPG(90);   // quality 90 of 100: small file, almost no loss
        Destroy(screenshot);                   // we only needed the bytes: free the memory
        Destroy(square);

        if (saveLastCapture)
        {
            // Application.dataPath is the Assets folder; ".." goes up to the project folder
            string folder = Path.Combine(Application.dataPath, "..", "Captures");
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(Path.Combine(folder, "last_capture.jpg"), jpg);
        }

        // A form with one file in the field "file", the name the API expects (UploadFile file)
        WWWForm form = new WWWForm();
        form.AddBinaryData("file", jpg, "capture.jpg", "image/jpeg");

        using (UnityWebRequest request = UnityWebRequest.Post(apiUrl, form))
        {
            request.timeout = 30;   // the first prediction can be slow while the model warms up
            Debug.Log("Sending the photo to the API...");

            // Wait for the answer without freezing the scene
            yield return request.SendWebRequest();

            if (request.result != UnityWebRequest.Result.Success)
            {
                // Connection problem (API not running) or an error answer such as 400
                Debug.LogError("The API could not identify the photo."
                               + "\nHTTP code: " + request.responseCode
                               + "\nError: " + request.error
                               + "\nAnswer: " + request.downloadHandler.text);
                busy = false;
                yield break;
            }

            // Turn the JSON text into a TreeAnswer object
            TreeAnswer answer = JsonUtility.FromJson<TreeAnswer>(request.downloadHandler.text);
            if (answer == null || string.IsNullOrEmpty(answer.species))
            {
                Debug.LogError("The answer does not have the expected format: " + request.downloadHandler.text);
                busy = false;
                yield break;
            }

            // For now, write the answer in the Console (step 8.4 will show it as a 3D label)
            string verdict = answer.sure ? "Sure" : "Not sure";
            Debug.Log(verdict + ": " + answer.species + " (" + answer.common_name_es + " / "
                      + answer.common_name_ca + "), " + Mathf.RoundToInt(answer.confidence * 100) + "%");
            foreach (SpeciesGuess guess in answer.top3)
            {
                Debug.Log("  " + guess.species + ": " + Mathf.RoundToInt(guess.confidence * 100) + "%");
            }
        }

        busy = false;
    }

    // Draws the white viewfinder every frame. The lines sit just outside the square,
    // so they are never part of the photo that is sent.
    private void OnGUI()
    {
        float side = Screen.height * viewfinderSize;
        float left = (Screen.width - side) / 2f;
        float top = (Screen.height - side) / 2f;
        float line = 3f;   // line thickness in pixels
        Texture2D white = Texture2D.whiteTexture;

        GUI.DrawTexture(new Rect(left - line, top - line, side + 2 * line, line), white);   // top
        GUI.DrawTexture(new Rect(left - line, top + side, side + 2 * line, line), white);   // bottom
        GUI.DrawTexture(new Rect(left - line, top, line, side), white);                     // left
        GUI.DrawTexture(new Rect(left + side, top, line, side), white);                     // right
    }
}
