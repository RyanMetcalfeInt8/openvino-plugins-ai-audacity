#include "OVModelManager.h"
#include "OpenVINOPluginPrefs.h"
#include "model_manager/http_client.h"
#include "model_manager/model_downloader.h"
#include "model_manager/model_store.h"
#include <thread>
#include <chrono>
#include <sstream>
#include <future>
#include <array>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <wx/textfile.h>

#include <wx/file.h>
#include <wx/log.h>

namespace {

std::string BuildInstallDetails(
   const std::string& effect,
   const std::string& modelName,
   const std::string& stage,
   const std::string& message,
   const std::string& resource = {},
   const std::string& extra = {});

std::string BuildInstallDetails(
   const std::string& effect,
   const std::string& modelName,
   const std::string& stage,
   const std::string& message,
   const std::string& resource,
   const std::string& extra)
{
   std::ostringstream stream;
   stream << "Effect: " << effect << "\n";
   stream << "Model: " << modelName << "\n";
   stream << "Stage: " << stage << "\n";
   stream << "Message: " << message;

   if (!resource.empty()) {
      stream << "\nResource: " << resource;
   }

   if (!extra.empty()) {
      stream << "\nDetails: " << extra;
   }

   return stream.str();
}

OVModelManager::InstallResult WrapInstallFailure(
   const std::string& effect,
   const std::string& requestedModel,
   const std::string& stage,
   const std::string& message,
   const OVModelManager::InstallResult& cause,
   const std::string& resource = {})
{
   std::ostringstream extra;
   if (!cause.summary.empty()) {
      extra << "Cause Summary: " << cause.summary;
   }

   if (!cause.details.empty()) {
      if (extra.tellp() > 0) {
         extra << "\n\n";
      }
      extra << cause.details;
   }

   return OVModelManager::InstallResult::Failure(
      message,
      BuildInstallDetails(effect, requestedModel, stage, message, resource, extra.str()));
}

}


std::shared_ptr<OVModelManager::ModelCollection> OVModelManager::GetModelCollection(const std::string& effect)
{
   auto it = mModelCollection.find(effect);
   if (it == mModelCollection.end())
   {
      // If effect not in the map, return empty model collection
      return std::make_shared<ModelCollection>();
   }

   return it->second;
}

OVModelManager::OVModelManager()
{
   auto model_install_path = FileNames::MkDir(wxFileName(OpenVINOPluginSettings::GetOrCreateModelDir(true)).GetFullPath());
   mSearchPaths.push_back(model_install_path);

   // initialize all of the details for all supported models.
   _populate_model_collection();

   // check which models are currently installed.
   _check_installed_models();
}

static inline std::vector<std::string> splitPath(const std::string& path, char delimiter = '/') {
   std::vector<std::string> parts;
   std::stringstream ss(path);
   std::string item;
   while (std::getline(ss, item, delimiter)) {
      if (!item.empty()) {
         parts.push_back(item);
      }
   }
   return parts;
}

static void _check_installed_model_impl(std::shared_ptr<OVModelManager::ModelInfo> model_info, const FilePath& search_path_base)
{
   model_info->installed = false;
   model_info->update_available = false;
   model_info->installation_path.clear();

   if (!model_info->dependencies.empty())
   {
      for (auto& d : model_info->dependencies) {
         _check_installed_model_impl(d, search_path_base);

         if (!d->installed)
         {
            if (d->update_available) {
               model_info->update_available = true;
            }
            // of the dependencies aren't installed, then no point in proceeding.
            return;
         }
      }
   }

   // The files and the revision stamp are checked by the code that is shared with the Audacity 4 extension
   // (model_manager/model_store.h): all the files of the model with the size of the manifest, and a stamp with the
   // revision that this build expects.
   const auto* manifest_model = ov_models::findModelInfo(model_info->model_id);
   if (!manifest_model)
   {
      return;
   }

   const std::string root = search_path_base.ToUTF8().data();
   if (!ov_models::missingPartFiles(*manifest_model, root).empty())
   {
      return;
   }

   if (!ov_models::revisionCurrent(*manifest_model, root)) {
      model_info->update_available = true;
      wxLogInfo("OVModelManager: model '%s' is present but its revision stamp is missing or does not match this plugin build; update/reinstall required.",
         model_info->model_name.c_str());
      return;
   }

   auto split_path = splitPath(model_info->relative_path);
   auto fullInstallationPath = search_path_base;
   for (int i = 0; i < split_path.size(); i++)
   {
      fullInstallationPath = wxFileName(fullInstallationPath, wxString(split_path[i])).GetFullPath();
   }

   model_info->installed = true;
   model_info->installation_path = fullInstallationPath.ToStdString();
}

void OVModelManager::_check_installed_model(std::shared_ptr<ModelInfo> model_info)
{
   for (auto& search_path_base : mSearchPaths)
   {
      _check_installed_model_impl(model_info, search_path_base);
      if (model_info->installed)
         break;
   }
}

void OVModelManager::_check_installed_models()
{
   for (auto& collection_pair : mModelCollection)
   {
      auto& collection = collection_pair.second;
      for (auto& model_info : collection->models)
      {
         _check_installed_model(model_info);
      }
   }
}

OVModelManager::InstallResult OVModelManager::install_model_size(std::shared_ptr<ModelInfo> model_info, size_t& total_size)
{
   total_size = 0;
   if (!model_info) {
      wxLogError("OVModelManager::install_model_size called on null model_info.");
      return InstallResult::Failure(
         "Model size calculation failed.",
         BuildInstallDetails({}, {}, "Size Check", "install_model_size received a null model pointer."));
   }

   for (const auto& file : model_info->files) {
      if (file.expected_size == 0) {
         return InstallResult::Failure(
            "Model size metadata is missing.",
            BuildInstallDetails({}, model_info->model_name, "Size Check",
               "Model manifest lock data did not provide expected_size for one or more files.",
               file.name,
               "All files must include expected_size before download starts."));
      }

      total_size += static_cast<size_t>(file.expected_size);
   }

   return InstallResult::Success();
}

OVModelManager::InstallResult OVModelManager::install_model(std::string effect, std::string model_id, ProgressCallback callback)
{
   try {
      auto it = mModelCollection.find(effect);
      if (it == mModelCollection.end()) {
         wxLogError("OVModelManager: model collection for effect '%s' not found.", effect.c_str());
         return InstallResult::Failure(
            "Model install failed before download started.",
            BuildInstallDetails(effect, model_id, "Lookup", "No model collection was found for the requested effect."));
      }

      std::shared_ptr<ModelInfo> model_info;
      auto collection = it->second;
      bool bFound = false;
      for (auto& info : collection->models) {
         if (info->model_name == model_id) {
            model_info = info;
            bFound = true;
         }
      }

      if (!bFound) {
         wxLogError("OVModelManager: model info for model_id '%s' not found.", model_id.c_str());
         return InstallResult::Failure(
            "Model install failed before download started.",
            BuildInstallDetails(effect, model_id, "Lookup", "No model info entry was found for the requested model."));
      }

      if (mSearchPaths.empty()) {
         return InstallResult::Failure(
            "Model install failed before download started.",
            BuildInstallDetails(effect, model_id, "Path Setup", "No model installation directory is configured."));
      }

      const auto* manifest_model = ov_models::findModelInfo(model_info->model_id);
      if (!manifest_model) {
         return InstallResult::Failure(
            "Model install failed before download started.",
            BuildInstallDetails(effect, model_id, "Lookup", "The model is not in the download manifest.", model_info->model_id));
      }

      auto client = ov_models::makeHttpClient();
      if (!client) {
         return InstallResult::Failure(
            "This build cannot download models.",
            BuildInstallDetails(effect, model_id, "Network", "There is no HTTP download backend for this platform. Copy the model files into the model folder by hand."));
      }

      auto& base_openvino_models_path = mSearchPaths[0];
      const std::string root = base_openvino_models_path.ToUTF8().data();

      // The download itself (which files are missing, resuming, retries, checking size and SHA-256, putting the files in
      // place, the revision stamps) is the code that the Audacity 4 extension uses too: model_manager/model_downloader.h
      ov_models::ModelDownloader downloader(*client);
      const auto install_result = downloader.install(*manifest_model, root,
         [&callback](const ov_models::InstallProgress& progress) {
            if (callback && progress.bytesTotal > 0) {
               callback(static_cast<float>(static_cast<double>(progress.bytesDone) / static_cast<double>(progress.bytesTotal)));
            }
            return true;
         });

      switch (install_result.status) {
      case ov_models::InstallStatus::Installed:
         break;
      case ov_models::InstallStatus::Cancelled:
         return InstallResult::Failure(
            "Model install was cancelled.",
            BuildInstallDetails(effect, model_id, "Download", "The download was cancelled."));
      case ov_models::InstallStatus::Failed:
      default:
         wxLogError("OVModelManager: install of '%s' failed: %s", model_id.c_str(), install_result.error.c_str());
         return InstallResult::Failure(
            "Model download failed.",
            BuildInstallDetails(effect, model_id, "Download", install_result.error));
      }

      // re-check the dependencies and this model, in the folder that we installed to.
      for (auto& d : model_info->dependencies) {
         _check_installed_model_impl(d, base_openvino_models_path);
      }
      _check_installed_model_impl(model_info, base_openvino_models_path);

      if (model_info->installed) {
         auto callback_it = mInstallCallbacks.find(effect);
         if (callback_it != mInstallCallbacks.end())
         {
            callback_it->second(model_info->model_name);
         }

         return InstallResult::Success();
      }

      return InstallResult::Failure(
         "Model files did not verify after download.",
         BuildInstallDetails(effect, model_id, "Verification", "Download completed, but the expected installed files were not found in the target directory.", base_openvino_models_path.ToStdString()));
   }
   catch (const std::exception& error) {
      wxLogError("OVModelManager: exception while installing model '%s'. Exception: %s", model_id.c_str(), error.what());
      return InstallResult::Failure(
         "Unexpected exception while installing the model.",
         BuildInstallDetails(effect, model_id, "Exception", "install_model caught an unexpected exception.", {}, error.what()));
   }
}

void OVModelManager::register_installed_callback(const std::string& effect, InstalledCallback callback)
{
   // For the 2nd+ register call, don't insert it.
   if (mInstallCallbacks.count(effect) == 0) {
      mInstallCallbacks.insert({ effect, callback });
   }
}
