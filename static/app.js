Dropzone.autoDiscover = false;

function init() {
    let dz = new Dropzone("#dropzone", {
        url: "/classify_and_describe",
        maxFiles: 1,
        addRemoveLinks: true,
        autoProcessQueue: false
    });

    dz.on("addedfile", function () {
        if (dz.files[1] != null) dz.removeFile(dz.files[0]);
    });

    dz.on("complete", function (file) {
        let imageData = file.dataURL;

        $.post("/classify_and_describe", { image_data: imageData })
            .done(function (data) {
                if (!data || data.error) {
                    $("#error").show();
                    $("#error p").text(data.error || "Unknown error");
                    $("#resultHolder").hide();
                    $("#classTable").hide();
                    return;
                }

                $("#error").hide();
                $("#resultHolder").show().html(`
                    <div class="player-card">
                        <img src="${data.image_data}" alt="${data.predicted_name}" class="predicted-img">
                        <h4>${data.predicted_name}</h4>
                        <p><strong>Description:</strong> ${data.description}</p>
                        <p><strong>Stats:</strong> ${data.stats}</p>
                        <p><strong>Greatest Match:</strong> ${data.greatest_match}</p>
                        <p><strong>Achievements:</strong> ${data.achievements}</p>
                    </div>
                `);
                $("#classTable").show();

                if (data.classification_details) {
                    let classDict = data.classification_details.class_dictionary;
                    let probs = data.classification_details.class_probability;
                    for (let name in classDict) {
                        let idx = classDict[name];
                        $(`#score_${name}`).html(probs[idx].toFixed(2));
                    }
                }
            })
            .fail(function (xhr) {
                let errMsg = xhr.responseJSON && xhr.responseJSON.error
                    ? xhr.responseJSON.error
                    : "Unknown error";
                $("#error").show();
                $("#error p").text(errMsg);
                $("#resultHolder").hide();
                $("#classTable").hide();
            });
    });

    $("#submitBtn").on("click", function () {
        dz.processQueue();
    });
}

$(document).ready(function () {
    $("#error").hide();
    $("#resultHolder").hide();
    $("#classTable").hide();
    init();
});
